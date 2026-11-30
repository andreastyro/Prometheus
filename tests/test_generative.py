"""Phase 18: VAEs and diffusion. CPU, a few seconds.

    python tests/test_generative.py
"""
import os
import sys
import tempfile

import numpy as np
import prometheus as p
from prometheus.models import DDPM, EMA, ConvVAE, DiffusionUNet, NoiseSchedule, gaussian_kl, timestep_embedding

CHECKS, FAILURES = [0], []


def check(name, ok, detail=""):
    CHECKS[0] += 1
    print("  %-62s %s %s" % (name, "ok" if ok else "** FAIL **", detail))
    if not ok:
        FAILURES.append(name)


def T(a):
    return p.Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32), list(a.shape))


def arr(t):
    return np.array(t.numpy(), dtype=np.float64).reshape(t.shape)


def test_kl():
    print("\n=== gaussian_kl ===")
    rng = np.random.default_rng(0)
    mu, lv = rng.standard_normal((4, 3, 2, 2)), rng.standard_normal((4, 3, 2, 2)) * 0.5
    want = 0.5 * np.sum(mu ** 2 + np.exp(lv) - lv - 1) / 4
    got = gaussian_kl(T(mu), T(lv)).item()
    check("closed form, summed over latents, mean over batch", abs(got - want) < 1e-4 * abs(want), "%.5f vs %.5f" % (got, want))
    check("zero at the prior", abs(gaussian_kl(T(np.zeros((2, 5))), T(np.zeros((2, 5)))).item()) < 1e-7)
    m = T(mu)
    m.requires_grad = True
    l = T(lv)
    l.requires_grad = True
    gaussian_kl(m, l).backward()
    check("d/dmu = mu / B", np.abs(np.array(m.grad).reshape(mu.shape) - mu / 4).max() < 1e-5)
    check("d/dlogvar = (exp(logvar) - 1) / 2B", np.abs(np.array(l.grad).reshape(lv.shape) - (np.exp(lv) - 1) / 8).max() < 1e-5)


def test_vae():
    print("\n=== ConvVAE ===")
    p.Tensor.manual_seed(0)
    vae = ConvVAE(1, 4, 16)
    # structured images (a filled rectangle each), which a latent can compress
    r = np.random.default_rng(1)
    x = np.zeros((8, 1, 32, 32), np.float32)
    for i in range(8):
        y0, x0 = r.integers(0, 16, 2)
        x[i, 0, y0:y0 + r.integers(6, 16), x0:x0 + r.integers(6, 16)] = 1.0
    logits, mu, lv = vae.forward(T(x))
    check("shapes: image -> 4x8x8 latent -> image", list(mu.shape) == [8, 4, 8, 8] and list(logits.shape) == [8, 1, 32, 32])
    opt = p.Adam(vae.parameters(), 3e-3)
    first = None
    for _ in range(40):
        tot, rec, kl = vae.loss(T(x))
        first = first or tot.item()
        tot.backward()
        opt.step()
        opt.zero_grad()
    check("the negative ELBO falls on a fixed batch", tot.item() < 0.8 * first, "%.1f -> %.1f" % (first, tot.item()))


def test_schedule():
    print("\n=== NoiseSchedule, timestep embedding ===")
    for kind in ("linear", "cosine"):
        s = NoiseSchedule(1000, kind)
        check("%s: abar falls from ~1 to ~0" % kind,
              np.all(np.diff(s.abar) < 0) and s.abar[0] > 0.99 and s.abar[-1] < 1e-3, "%.4f .. %.2e" % (s.abar[0], s.abar[-1]))
    s = NoiseSchedule(1000)
    rng = np.random.default_rng(2)
    x0 = np.full((20000, 1), 0.5)
    xt = s.q_sample(x0, np.full(20000, 500), rng.standard_normal((20000, 1)))
    a = s.abar[500]
    check("q_sample: mean sqrt(abar) x0, variance 1 - abar",
          abs(xt.mean() - np.sqrt(a) * 0.5) < 0.02 and abs(xt.var() - (1 - a)) < 0.02)
    e = timestep_embedding(np.array([0, 1, 500]), 32)
    check("embedding: distinct steps, nearby ones close",
          np.linalg.norm(e[0] - e[1]) < np.linalg.norm(e[0] - e[2]) and e.shape == (3, 32))


class Oracle:
    """The ideal noise predictor when the data is one point x*: eps = (x_t - sqrt(abar) x*) / sqrt(1 - abar)."""
    num_classes = None

    def __init__(self, s, target):
        self.s, self.target = s, target

    def forward(self, x, t, y=None):
        a = self.s.abar[t].reshape(-1, 1, 1, 1)
        xt = arr(x)
        return T((xt - np.sqrt(a) * self.target) / np.sqrt(1 - a))


def test_samplers():
    print("\n=== samplers, against the ideal network ===")
    s = NoiseSchedule(1000)
    target = np.random.default_rng(3).uniform(-0.9, 0.9, (1, 1, 4, 4))
    d = DDPM(Oracle(s, target), s)
    x = d.sample(6, (1, 4, 4), "ddim", steps=20)
    check("DDIM recovers the data point", np.abs(x - target).max() < 1e-4, "max error %.1e" % np.abs(x - target).max())
    x = d.sample(6, (1, 4, 4), "ddpm")
    check("DDPM recovers the data point", np.abs(x - target).max() < 1e-3, "max error %.1e" % np.abs(x - target).max())
    x, frames = d.sample(2, (1, 4, 4), "ddim", steps=10, frames=5)
    check("snapshots along the way", len(frames) == 5 and frames[0].shape == (2, 1, 4, 4))
    _, guesses = d.sample(2, (1, 4, 4), "ddim", steps=10, frames=5, snapshot="x0")
    check("x0 snapshots: the guess is the data point from the first step",
          np.abs(guesses[0] - target).max() < 1e-4 and np.abs(frames[0] - target).max() > 0.1)


def test_unet():
    print("\n=== DiffusionUNet, training ===")
    p.Tensor.manual_seed(0)
    net = DiffusionUNet(1, 16, (1, 2), num_classes=10)
    x = T(np.random.default_rng(4).standard_normal((2, 1, 16, 16)))
    a = arr(net.forward(x, np.array([10, 10]), np.array([3, 3])))
    b = arr(net.forward(x, np.array([900, 900]), np.array([3, 3])))
    c = arr(net.forward(x, np.array([10, 10]), np.array([7, 7])))
    check("output has the input's shape", a.shape == (2, 1, 16, 16))
    check("the step changes the prediction", np.abs(a - b).max() > 1e-4)
    check("the label changes the prediction", np.abs(a - c).max() > 1e-4)
    d = DDPM(net, NoiseSchedule(100))
    lab = np.array([3, 3])
    same = lambda **k: d.sample(2, (1, 16, 16), "ddim", steps=4, rng=np.random.RandomState(0), **k)
    check("guidance 0 is the unconditional model, 1 the conditional one",
          np.abs(same(y=lab, guidance=0.0) - same()).max() < 1e-6 and
          np.abs(same(y=lab, guidance=1.0) - same(y=lab, guidance=0.0)).max() > 1e-5)
    # overfit one batch: the noise-prediction loss falls
    net = DiffusionUNet(1, 16, (1, 2))
    d = DDPM(net, NoiseSchedule(100))
    opt = p.Adam(net.parameters(), 2e-3)
    x0 = np.tile(np.linspace(-1, 1, 16, dtype=np.float32), (8, 1, 16, 1))
    rng = np.random.RandomState(0)
    losses = []
    for _ in range(60):
        l = d.loss(x0, rng=rng)
        l.backward()
        opt.step()
        opt.zero_grad()
        losses.append(l.item())
    check("noise MSE falls", np.mean(losses[-10:]) < 0.6 * np.mean(losses[:10]),
          "%.3f -> %.3f" % (np.mean(losses[:10]), np.mean(losses[-10:])))
    ema = EMA(net.parameters(), 0.9)
    w = arr(net.parameters()[0]).copy()
    for _ in range(5):
        l = d.loss(x0, rng=rng)
        l.backward()
        opt.step()
        opt.zero_grad()
        ema.update()
    now = arr(net.parameters()[0]).copy()
    with ema.applied():
        inside = arr(net.parameters()[0]).copy()
    check("EMA: applied() swaps the average in and back out",
          np.abs(inside - ema.shadow[0]).max() < 1e-6 and np.abs(arr(net.parameters()[0]) - now).max() < 1e-7
          and np.abs(inside - now).max() > 0 and np.abs(inside - w).max() > 0)


def test_png():
    print("\n=== save_image_grid ===")
    path = os.path.join(tempfile.mkdtemp(), "g.png")
    a = np.random.default_rng(5).random((6, 5, 7))
    p.datasets.save_image_grid(a, path, nrow=3, pad=1)
    try:
        from PIL import Image
    except ImportError:
        print("  (PIL not installed: PNG read back skipped)")
        return
    im = np.array(Image.open(path))
    check("PNG reads back: size and pixels", im.shape == (2 * 6 + 1, 3 * 8 + 1) and
          abs(int(im[1, 1]) - int(a[0, 0, 0] * 255 + 0.5)) <= 1)


def main():
    test_kl()
    test_vae()
    test_schedule()
    test_samplers()
    test_unet()
    test_png()
    print("\n%d checks, %d failed" % (CHECKS[0], len(FAILURES)))
    print("PASS" if not FAILURES else "FAIL")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
