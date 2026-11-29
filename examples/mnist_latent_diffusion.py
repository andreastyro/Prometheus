"""Latent diffusion on MNIST, Stable Diffusion's recipe at small scale: the DDPM
runs inside the 8x8x4 latent space of the VAE from examples/mnist_vae.py and
the VAE's decoder turns its output back into pixels. Class-conditional, with
classifier-free guidance: ask for a 7 and get a 7.

    python examples/mnist_vae.py                  # first: the VAE
    python examples/mnist_latent_diffusion.py     # ~25 min on a laptop CPU

Each step is ~4x cheaper than pixel-space diffusion (256 numbers instead of
1,024, and a smaller UNet), which is the whole point of the recipe.

Writes to --out: digits.png (row d: eight samples of digit d, guidance 3),
guidance.png (the same noise at guidance 0, 1, 3, 5), samples.npy and
labels.npy (for examples/generative_report.py), log.json, unet.safetensors.
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import prometheus as p
from prometheus.models import DDPM, EMA, ConvVAE, DiffusionUNet, NoiseSchedule

ap = argparse.ArgumentParser()
ap.add_argument("--vae", default="build/runs/mnist_vae")
ap.add_argument("--steps", type=int, default=10000)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--base", type=int, default=64)
ap.add_argument("--guidance", type=float, default=3.0)
ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
ap.add_argument("--out", default="build/runs/mnist_latent_diffusion")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ckpt-every", type=int, default=1000, help="checkpoint period; a rerun resumes from the last one")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.RandomState(args.seed)
p.Tensor.manual_seed(args.seed)
dev = p.cuda if args.device == "cuda" else None


def T(a):
    t = p.Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32), list(a.shape))
    return t.cuda() if dev else t


def arr(t):
    return np.array(t.numpy(), dtype=np.float32).reshape(t.shape)


# ── the VAE, frozen: encode the training set once ───────────────────────────
vlog = json.load(open(os.path.join(args.vae, "log.json")))
vae = ConvVAE(1, vlog["args"]["latent"], vlog["args"]["width"])
for dst, src in zip(vae.parameters(), p.load_model(os.path.join(args.vae, "vae.safetensors"))):
    dst.copy_from(src)
if dev:
    vae.cuda()
C = vlog["args"]["latent"]
scale = 1.0 / vlog["latent_std"]          # Stable Diffusion's "scale factor": unit-variance latents

x_train, y_train = p.datasets.mnist()[:2]
x_train = np.pad(x_train.astype(np.float32) / 255.0, ((0, 0), (2, 2), (2, 2)))[:, None]
p.set_grad_enabled(False)
t0 = time.time()
z_train = np.concatenate([arr(vae.encode(T(x_train[i:i + 1000]))[0]) for i in range(0, len(x_train), 1000)]) * scale
p.set_grad_enabled(True)
print("encoded %d images to %s latents in %.0f s (std %.2f after scaling)"
      % (len(z_train), z_train.shape[1:], time.time() - t0, z_train.std()))


def decode(z):
    p.set_grad_enabled(False)
    try:
        return 1.0 / (1.0 + np.exp(-arr(vae.decode(T(z / scale)))))
    finally:
        p.set_grad_enabled(True)


# ── the diffusion model in latent space ─────────────────────────────────────
net = DiffusionUNet(C, args.base, (1, 2), num_classes=10)
if dev:
    net.cuda()
params = net.parameters()
opt = p.Adam(params, args.lr)
ema = EMA(params, 0.999)
ddpm = DDPM(net, NoiseSchedule(1000), device=dev)
print("latent DiffusionUNet: %d parameters" % net.num_parameters())

log = {"args": vars(args), "train": []}
t0, avg, start = time.time(), None, 1
ckpt = os.path.join(args.out, "ckpt")
if os.path.exists(ckpt + ".pkl"):          # resume: weights, Adam moments, EMA, data order, log
    with open(ckpt + ".pkl", "rb") as f:
        st = pickle.load(f)
    for dst, src in zip(params, p.load_model(ckpt + "_unet.safetensors")):
        dst.copy_from(src)
    opt.load_state(ckpt + "_adam.bin")
    ema.shadow, ema.n = st["ema"], st["ema_n"]
    rng.set_state(st["rng"])
    log, avg, start = st["log"], st["avg"], st["step"] + 1
    t0 -= st["seconds"]
    print("resumed from step %d" % st["step"])


def save_ckpt(step):
    p.save_model(ckpt + "_unet.safetensors", params)
    opt.save_state(ckpt + "_adam.bin")
    with open(ckpt + ".tmp", "wb") as f:
        pickle.dump({"step": step, "ema": ema.shadow, "ema_n": ema.n, "rng": rng.get_state(), "log": log,
                     "avg": avg, "seconds": time.time() - t0}, f)
    os.replace(ckpt + ".tmp", ckpt + ".pkl")


for step in range(start, args.steps + 1):
    opt.lr = args.lr * min(1.0, step / 200)
    idx = rng.randint(0, len(z_train), args.batch)
    loss = ddpm.loss(z_train[idx], y=y_train[idx].astype(np.int64), rng=rng)
    loss.backward()
    p.clip_grad_norm(params, 1.0, return_norm=False)
    opt.step()
    opt.zero_grad()
    ema.update()
    v = loss.item()
    avg = v if avg is None else 0.98 * avg + 0.02 * v
    if step % 100 == 0:
        log["train"].append([step, avg])
        print("step %5d  noise MSE %.4f  (%.0f s)" % (step, avg, time.time() - t0), flush=True)
    if step % args.ckpt_every == 0 and step < args.steps:
        save_ckpt(step)
log["seconds"] = time.time() - t0

with ema.applied():
    p.save_model(os.path.join(args.out, "unet.safetensors"), params)
    labels = np.repeat(np.arange(10), 8)
    z = ddpm.sample(80, (C, 8, 8), "ddim", steps=50, y=labels, guidance=args.guidance, clip=None,
                    rng=np.random.RandomState(1))
    p.datasets.save_image_grid(decode(z), os.path.join(args.out, "digits.png"), nrow=8)
    # one noise, four guidance strengths: 0 is the unconditional model
    rows = []
    for w in (0.0, 1.0, 3.0, 5.0):
        z = ddpm.sample(10, (C, 8, 8), "ddim", steps=50, y=np.arange(10), guidance=w, clip=None,
                        rng=np.random.RandomState(2))
        rows.append(decode(z))
    p.datasets.save_image_grid(np.concatenate(rows), os.path.join(args.out, "guidance.png"), nrow=10)
    s0 = time.time()
    labels = np.repeat(np.arange(10), 50)
    many = np.concatenate([decode(ddpm.sample(100, (C, 8, 8), "ddim", steps=50, y=labels[i:i + 100],
                                              guidance=args.guidance, clip=None, rng=np.random.RandomState(10 + i)))
                           for i in range(0, 500, 100)])
    log["sample_seconds_per_100"] = (time.time() - s0) / 5
np.save(os.path.join(args.out, "samples.npy"), many)
np.save(os.path.join(args.out, "labels.npy"), labels)
with open(os.path.join(args.out, "log.json"), "w") as f:
    json.dump(log, f)
print("trained in %.0f s; 100 samples (50 DDIM steps, guided) in %.1f s"
      % (log["seconds"], log["sample_seconds_per_100"]))
