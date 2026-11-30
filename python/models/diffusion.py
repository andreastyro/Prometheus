"""Diffusion: learn to undo noise, then generate by denoising pure noise.

    from prometheus.models import DiffusionUNet, NoiseSchedule, DDPM

    net = DiffusionUNet(in_channels=1, base_channels=32, channel_mults=(1, 2, 2))
    ddpm = DDPM(net, NoiseSchedule(1000))
    loss = ddpm.loss(x0)                         # x0: numpy [B, C, H, W] scaled to about [-1, 1]
    loss.backward(); opt.step(); opt.zero_grad()
    images = ddpm.sample(16, (1, 32, 32), method="ddim", steps=50)

The idea (Ho et al., 2020). The forward process adds Gaussian noise over T
steps, x_t = sqrt(abar_t) * x0 + sqrt(1 - abar_t) * eps, until x_T is pure
noise; abar_t (the product of the alphas = 1 - betas) falls from ~1 to ~0. A
network eps_theta(x_t, t) is trained to recover eps -- a plain MSE, which is
the ELBO's per-step Gaussian KLs with their weights dropped. Generation runs
the process backwards: start from noise, and at each step remove the noise
the network predicts.

The noise arithmetic is numpy: none of it has parameters, so only the
network's forward and backward run in Prometheus.
"""
import math

import numpy as np

import prometheus as p

from .base import Model
from .vae import silu


# ── the forward (noising) process ────────────────────────────────────────────

class NoiseSchedule:
    """betas over T steps and the quantities derived from them.

        NoiseSchedule(T=1000, kind="linear")   # betas 1e-4 -> 0.02, DDPM's
        NoiseSchedule(T=1000, kind="cosine")   # Nichol & Dhariwal: abar follows a cosine,
                                               # less time spent on near-pure noise

    abar[t] is how much of the clean image is left at step t (as a fraction of
    variance): x_t = sqrt(abar[t]) x0 + sqrt(1 - abar[t]) eps.
    """

    def __init__(self, T=1000, kind="linear", beta_start=1e-4, beta_end=0.02):
        self.T = T
        if kind == "linear":
            betas = np.linspace(beta_start, beta_end, T, dtype=np.float64)
        elif kind == "cosine":
            s = 0.008
            f = np.cos((np.arange(T + 1) / T + s) / (1 + s) * math.pi / 2) ** 2
            betas = np.clip(1 - f[1:] / f[:-1], 0, 0.999)
        else:
            raise ValueError("kind must be 'linear' or 'cosine'")
        self.betas = betas
        self.alphas = 1.0 - betas
        self.abar = np.cumprod(self.alphas)
        self.abar_prev = np.append(1.0, self.abar[:-1])
        # the variance of the true reverse step q(x_{t-1} | x_t, x0)
        self.posterior_var = betas * (1.0 - self.abar_prev) / (1.0 - self.abar)

    def q_sample(self, x0, t, eps):
        """x_t from x0 in one jump, for a batch of steps t ([B] ints)."""
        a = self.abar[t].reshape(-1, *([1] * (x0.ndim - 1)))
        return (np.sqrt(a) * x0 + np.sqrt(1.0 - a) * eps).astype(np.float32)


def timestep_embedding(t, dim):
    """Sinusoidal embedding of integer steps t ([B]) -> [B, dim], as the
    transformer's positions: sin / cos at geometrically spaced frequencies, so
    nearby steps get similar vectors and the network can tell 10 from 900."""
    half = dim // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(half) / half)
    a = np.asarray(t, dtype=np.float64)[:, None] * freqs[None]
    return np.concatenate([np.sin(a), np.cos(a)], axis=1).astype(np.float32)


# ── the denoising network ────────────────────────────────────────────────────

def _tensor(a, like=None):
    t = p.Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32), list(a.shape))
    return t.cuda() if like is not None and like.device == p.cuda else t


class _ResBlock:
    """GroupNorm -> SiLU -> conv, plus the step embedding as a per-channel
    shift, then GroupNorm -> SiLU -> conv, around a residual connection. The
    shift is how every block learns what noise level it is looking at."""

    def __init__(self, in_c, out_c, emb_dim, groups=8):
        self.n1 = p.GroupNorm(min(groups, in_c), in_c)
        self.c1 = p.Conv2D(in_c, out_c, 3, 1, 1)
        self.emb = p.Linear(emb_dim, out_c)
        self.n2 = p.GroupNorm(groups, out_c)
        self.c2 = p.Conv2D(out_c, out_c, 3, 1, 1)
        self.skip = p.Conv2D(in_c, out_c, 1) if in_c != out_c else None
        self.out_c = out_c

    def forward(self, x, emb):
        h = self.c1.forward(silu(self.n1.forward(x)))
        shift = p.reshape(self.emb.forward(silu(emb)), [emb.shape[0], self.out_c, 1, 1])
        h = p.add(h, shift)                       # broadcast over height and width
        h = self.c2.forward(silu(self.n2.forward(h)))
        return p.add(h, self.skip.forward(x) if self.skip else x)

    def sublayers(self):
        return [m for m in (self.n1, self.c1, self.emb, self.n2, self.c2, self.skip) if m is not None]

    def parameters(self):
        return [t for m in self.sublayers() for t in m.parameters()]


class DiffusionUNet(Model):
    """The UNet of Phase 16 made into a noise predictor: it also takes the step
    t (and optionally a class label), and its blocks are residual.

        DiffusionUNet(in_channels=1, base_channels=32, channel_mults=(1, 2, 2), num_classes=None)

    channel_mults sets the levels: (1, 2, 2) on 32x32 runs blocks at 32, 16 and
    8 pixels with 32, 64, 64 channels. Each level's output is kept and joined
    back on the way up (the skip connections), so detail lost by downsampling
    returns. Output: the predicted noise, the input's shape.

    With num_classes, a label embedding is added to the step embedding; label
    num_classes means "no label", which classifier-free guidance needs.
    """

    def __init__(self, in_channels=1, base_channels=32, channel_mults=(1, 2, 2), num_classes=None, groups=8):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.t_dim = base_channels
        emb = base_channels * 4
        self.emb1 = self.add("time_mlp1", p.Linear(self.t_dim, emb))
        self.emb2 = self.add("time_mlp2", p.Linear(emb, emb))
        self.label = self.add("label_emb", p.Embedding(num_classes + 1, emb)) if num_classes else None
        self.inc = self.add("in_conv", p.Conv2D(in_channels, base_channels, 3, 1, 1))

        chans = [base_channels * m for m in channel_mults]
        self.downs, self.downsample = [], []
        prev = base_channels
        for i, c in enumerate(chans):
            self.downs.append(self.add("down%d" % (i + 1), _ResBlock(prev, c, emb, groups)))
            prev = c
            if i < len(chans) - 1:
                self.downsample.append(self.add("downsample%d" % (i + 1), p.Conv2D(c, c, 4, 2, 1)))
        self.mid1 = self.add("mid1", _ResBlock(prev, prev, emb, groups))
        self.mid2 = self.add("mid2", _ResBlock(prev, prev, emb, groups))
        self.ups, self.upsample = [None] * len(chans), [None] * len(chans)
        for i in reversed(range(len(chans))):
            self.ups[i] = self.add("up%d" % (i + 1), _ResBlock(prev + chans[i], chans[i], emb, groups))
            prev = chans[i]
            if i > 0:
                self.upsample[i] = self.add("upsample%d" % (i + 1), p.ConvTranspose2D(prev, prev, 4, 2, 1))
        self.out_norm = self.add("out_norm", p.GroupNorm(groups, prev))
        self.out = self.add("out_conv", p.Conv2D(prev, in_channels, 3, 1, 1))

    def embed(self, x, t, y=None):
        e = _tensor(timestep_embedding(t, self.t_dim), like=x)
        e = self.emb2.forward(silu(self.emb1.forward(e)))
        if self.label is not None:
            if y is None:
                y = np.full(len(t), self.num_classes)
            yt = p.Tensor(list(np.shape(y)), [float(v) for v in y], p.int64)
            e = p.add(e, self.label.forward(yt.cuda() if x.device == p.cuda else yt))
        return e

    def forward(self, x, t, y=None):
        """x [B, C, H, W] noisy input, t [B] steps (numpy ints), y [B] labels or None."""
        e = self.embed(x, t, y)
        h = self.inc.forward(x)
        skips = []
        for i, blk in enumerate(self.downs):
            h = blk.forward(h, e)
            skips.append(h)
            if i < len(self.downsample):
                h = self.downsample[i].forward(h)
        h = self.mid2.forward(self.mid1.forward(h, e), e)
        for i in reversed(range(len(self.ups))):
            h = self.ups[i].forward(p.concat_op([h, skips[i]], 1), e)
            if self.upsample[i] is not None:
                h = self.upsample[i].forward(h)
        return self.out.forward(silu(self.out_norm.forward(h)))

    def trace(self, x, t=None):
        t = np.zeros(x.shape[0], np.int64) if t is None else t
        return [("noise", self.forward(x, t))]


# ── training and sampling ────────────────────────────────────────────────────

class DDPM:
    """The diffusion process around a noise-predicting network.

        ddpm = DDPM(net, NoiseSchedule(1000))
        loss = ddpm.loss(x0, y=labels)            # one training step's loss
        x = ddpm.sample(n, shape, method="ddpm")  # T network calls
        x = ddpm.sample(n, shape, method="ddim", steps=50, y=labels, guidance=3.0)
    """

    def __init__(self, net, schedule=None, device=None):
        self.net = net
        self.s = schedule or NoiseSchedule(1000)
        self.device = device

    def _t(self, a):
        t = p.Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32), list(a.shape))
        return t.cuda() if self.device == p.cuda else t

    def loss(self, x0, y=None, p_uncond=0.1, rng=np.random):
        """|| eps - eps_theta(x_t, t) ||^2 at a random step per sample.

        x0 is numpy (data needs no gradient). With labels, a fraction p_uncond
        of them is replaced by "no label", so the one network also learns the
        unconditional prediction that guidance contrasts against.
        """
        b = x0.shape[0]
        t = rng.randint(0, self.s.T, size=b)
        eps = rng.standard_normal(x0.shape).astype(np.float32)
        xt = self.s.q_sample(x0, t, eps)
        if y is not None and self.net.num_classes:
            y = np.where(rng.random_sample(b) < p_uncond, self.net.num_classes, y)
        pred = self.net.forward(self._t(xt), t, y)
        return p.mse_loss(pred, self._t(eps))

    def _eps(self, x, t, y, guidance):
        tt = np.full(x.shape[0], t)
        run = lambda lab: np.array(self.net.forward(self._t(x), tt, lab).numpy()).reshape(x.shape)
        if y is None or guidance == 1.0:
            return run(y)                       # unconditional model, or the plain conditional one
        if guidance == 0.0:
            return run(None)                    # the label ignored
        # classifier-free guidance: u + w (c - u); w > 1 pushes away from the unconditional prediction
        c, u = run(y), run(None)
        return u + guidance * (c - u)

    def sample(self, n, shape, method="ddpm", steps=None, y=None, guidance=1.0, clip=1.0,
               rng=np.random, frames=0, snapshot="x"):
        """Generate n samples of `shape` (C, H, W) from pure noise.

        ddpm  the full T-step reverse chain; each step removes the predicted
              noise and adds a little fresh noise (it is a stochastic process)
        ddim  Song et al. 2021: deterministic jumps along a subsequence of
              `steps` steps -- each step estimates x0, then re-noises it to the
              next (lower) level. Same network, 20x fewer calls.
        clip  bound for the x0 estimate (pixels in [-1, 1]); None for latents.
        frames  also return this many snapshots along the way: of x itself
              (snapshot="x"), or of the network's current guess of the final
              image (snapshot="x0"), which shows the coarse shape being
              decided first and the detail last.
        Returns x (and the snapshots) as numpy.
        """
        p.set_grad_enabled(False)
        try:
            x = rng.standard_normal((n,) + tuple(shape)).astype(np.float32)
            T = self.s.T
            seq = list(range(T - 1, -1, -1)) if method == "ddpm" else \
                [int(v) for v in np.linspace(T - 1, 0, steps or 50).round()]
            keep = set(np.linspace(0, len(seq) - 1, frames).round().astype(int)) if frames else set()
            snaps = []
            for k, t in enumerate(seq):
                eps = self._eps(x, t, y, guidance)
                ab = self.s.abar[t]
                x0 = (x - np.sqrt(1 - ab) * eps) / np.sqrt(ab)
                if clip is not None:
                    x0 = np.clip(x0, -clip, clip)
                if method == "ddpm":
                    # the mean of q(x_{t-1} | x_t, x0), then noise of the posterior's variance
                    ab_prev = self.s.abar_prev[t]
                    mean = (np.sqrt(ab_prev) * self.s.betas[t] / (1 - ab)) * x0 + \
                           (np.sqrt(self.s.alphas[t]) * (1 - ab_prev) / (1 - ab)) * x
                    x = mean
                    if t > 0:
                        x = x + np.sqrt(self.s.posterior_var[t]) * rng.standard_normal(x.shape)
                else:
                    t_prev = seq[k + 1] if k + 1 < len(seq) else -1
                    ab_prev = self.s.abar[t_prev] if t_prev >= 0 else 1.0
                    # the noise implied by the (clipped) x0, so the two agree
                    eps = (x - np.sqrt(ab) * x0) / np.sqrt(1 - ab)
                    x = np.sqrt(ab_prev) * x0 + np.sqrt(1 - ab_prev) * eps
                x = x.astype(np.float32)
                if k in keep:
                    snaps.append(x.copy() if snapshot == "x" else x0.astype(np.float32))
            return (x, snaps) if frames else x
        finally:
            p.set_grad_enabled(True)


class EMA:
    """An exponential moving average of a model's weights, the copy diffusion
    models are sampled from: the raw weights jitter from step to step and give
    noticeably worse samples than their average over the last ~1/(1-decay) steps.

        ema = EMA(net.parameters(), decay=0.999)
        ...  opt.step(); ema.update()
        with ema.applied():  samples = ddpm.sample(...)
    """

    def __init__(self, params, decay=0.999):
        self.params = params
        self.decay = decay
        self.shadow = [self._get(t) for t in params]
        self.n = 0

    @staticmethod
    def _get(t):
        return np.array(t.numpy(), dtype=np.float32).reshape(t.shape)

    @staticmethod
    def _set(t, a):
        src = p.Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32), list(a.shape))
        t.copy_from(src.cuda() if t.device == p.cuda else src)

    def update(self):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))      # warm-up: early weights forgotten fast
        for i, t in enumerate(self.params):
            self.shadow[i] *= d
            self.shadow[i] += (1 - d) * self._get(t)

    def state(self):
        return [a.copy() for a in self.shadow]

    def applied(self):
        """A context in which the model holds the averaged weights."""
        ema = self

        class _Ctx:
            def __enter__(self):
                self.saved = [ema._get(t) for t in ema.params]
                for t, a in zip(ema.params, ema.shadow):
                    ema._set(t, a)

            def __exit__(self, *exc):
                for t, a in zip(ema.params, self.saved):
                    ema._set(t, a)
        return _Ctx()
