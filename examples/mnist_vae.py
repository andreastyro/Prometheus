"""A convolutional VAE on MNIST: compress digits to an 8x8x4 latent, reconstruct
them, and generate new ones by decoding samples from N(0, 1).

    python examples/mnist_vae.py                       # ~10 min on a laptop CPU
    python examples/mnist_vae.py --beta 0.5 --epochs 3

Writes to --out: reconstructions.png (top row originals, below them the
reconstructions), samples.png (decoded N(0, 1) draws), interpolation.png
(decoded points on the line between two digits' latents), log.json, and
vae.safetensors, which examples/mnist_latent_diffusion.py builds on.

The loss is the negative ELBO: the reconstruction's BCE summed over pixels,
plus beta times the KL from each image's posterior N(mu, sigma^2) to the prior
N(0, 1). beta ramps up from 0 over the first epoch (KL warm-up): starting with
the full KL lets the encoder give up on the latent before the decoder has
learned to use it (posterior collapse).
"""
import argparse
import json
import os
import time

import numpy as np
import prometheus as p
from prometheus.models import ConvVAE

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--latent", type=int, default=4, help="latent channels (the latent is 8x8)")
ap.add_argument("--width", type=int, default=64)
ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
ap.add_argument("--out", default="build/runs/mnist_vae")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(args.seed)
p.Tensor.manual_seed(args.seed)


def images(x):
    """uint8 [N, 28, 28] -> float [N, 1, 32, 32] in [0, 1] (padded to 32, which halves twice)."""
    return np.pad(x.astype(np.float32) / 255.0, ((0, 0), (2, 2), (2, 2)))[:, None]


def T(a):
    t = p.Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32), list(a.shape))
    return t.cuda() if args.device == "cuda" else t


def arr(t):
    return np.array(t.numpy(), dtype=np.float32).reshape(t.shape)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


x_train, _, x_test, y_test = p.datasets.mnist()
x_train, x_test = images(x_train), images(x_test)
vae = ConvVAE(1, args.latent, args.width)
if args.device == "cuda":
    vae.cuda()
params = vae.parameters()
opt = p.Adam(params, args.lr)
print("ConvVAE: %d parameters; latent %dx8x8 = %d numbers per 32x32 image"
      % (vae.num_parameters(), args.latent, args.latent * 64))

steps_per_epoch = len(x_train) // args.batch
warmup = steps_per_epoch
log = {"args": vars(args), "train": [], "test": []}


def test_elbo():
    p.set_grad_enabled(False)
    try:
        r = k = 0.0
        n = 0
        for i in range(0, 5000, 500):
            _, rec, kl = vae.loss(T(x_test[i:i + 500]))
            r += rec.item()
            k += kl.item()
            n += 1
        return r / n, k / n
    finally:
        p.set_grad_enabled(True)


t0 = time.time()
step = 0
for epoch in range(args.epochs):
    order = rng.permutation(len(x_train))
    for b in range(steps_per_epoch):
        beta = args.beta * min(1.0, step / warmup)
        x = x_train[order[b * args.batch:(b + 1) * args.batch]]
        total, rec, kl = vae.loss(T(x), beta)
        total.backward()
        p.clip_grad_norm(params, 10.0, return_norm=False)
        opt.step()
        opt.zero_grad()
        if step % 100 == 0:
            log["train"].append([step, rec.item(), kl.item(), beta])
            print("epoch %d step %5d  reconstruction %6.1f  KL %5.1f  beta %.2f  (%.0f s)"
                  % (epoch, step, rec.item(), kl.item(), beta, time.time() - t0), flush=True)
        step += 1
    r, k = test_elbo()
    log["test"].append([step, r, k])
    print("epoch %d: test reconstruction %.1f + KL %.1f = %.1f nats per image (negative ELBO at beta 1)"
          % (epoch, r, k, r + k), flush=True)

log["seconds"] = time.time() - t0
p.save_model(os.path.join(args.out, "vae.safetensors"), params)

# ── pictures ────────────────────────────────────────────────────────────────
p.set_grad_enabled(False)
pick = np.concatenate([np.where(y_test == d)[0][:2] for d in range(10)])     # two of each digit
orig = x_test[pick]
mu, logvar = vae.encode(T(orig))
recon = sigmoid(arr(vae.decode(mu)))
rows = []
for i in range(0, 20, 10):
    rows += [orig[i:i + 10], recon[i:i + 10]]
p.datasets.save_image_grid(np.concatenate(rows), os.path.join(args.out, "reconstructions.png"), nrow=10)

z = rng.standard_normal((64, args.latent, 8, 8)).astype(np.float32)
samples = sigmoid(arr(vae.decode(T(z))))
p.datasets.save_image_grid(samples, os.path.join(args.out, "samples.png"), nrow=8)

m = arr(mu)
lines = []
for a, b in ((0, 2), (2, 14), (6, 18), (8, 10), (12, 4)):        # pairs of different digits
    w = np.linspace(0, 1, 10, dtype=np.float32)[:, None, None, None]
    lines.append(sigmoid(arr(vae.decode(T((1 - w) * m[a] + w * m[b])))))
p.datasets.save_image_grid(np.concatenate(lines), os.path.join(args.out, "interpolation.png"), nrow=10)

# the latent's statistics: latent diffusion scales by 1 / std so its inputs are ~unit variance
mus = np.concatenate([arr(vae.encode(T(x_train[i:i + 1000]))[0]) for i in range(0, 10000, 1000)])
log["latent_mean"], log["latent_std"] = float(mus.mean()), float(mus.std())
with open(os.path.join(args.out, "log.json"), "w") as f:
    json.dump(log, f)
print("latent mean %.3f std %.3f; wrote %s in %.0f s" % (mus.mean(), mus.std(), args.out, log["seconds"]))
