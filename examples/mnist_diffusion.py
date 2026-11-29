"""DDPM on MNIST in pixel space: a UNet learns to predict the noise in noised
digits, then generates new digits from pure noise.

    python examples/mnist_diffusion.py                    # ~70 min on a laptop CPU
    python examples/mnist_diffusion.py --steps 2000 --device cuda

Writes to --out: samples_ddpm.png (the full 1000-step reverse chain),
samples_ddim.png (50 deterministic steps), progress_<step>.png along the way,
denoising.png (each row one sample, left to right from noise to digit),
samples.npy (for examples/generative_report.py), log.json, unet.safetensors
(the averaged weights).
"""
import argparse
import json
import os
import time

import numpy as np
import prometheus as p
from prometheus.models import DDPM, EMA, DiffusionUNet, NoiseSchedule

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=8000)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--base", type=int, default=32, help="UNet channels at full resolution")
ap.add_argument("--T", type=int, default=1000, help="diffusion steps")
ap.add_argument("--schedule", choices=["linear", "cosine"], default="linear")
ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
ap.add_argument("--out", default="build/runs/mnist_diffusion")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.RandomState(args.seed)
p.Tensor.manual_seed(args.seed)
dev = p.cuda if args.device == "cuda" else None

x_train = p.datasets.mnist()[0]
# [-1, 1], padded to 32x32: the noise is unit-variance, so the data should be on that scale too
x_train = (np.pad(x_train.astype(np.float32) / 127.5 - 1.0, ((0, 0), (2, 2), (2, 2)), constant_values=-1.0))[:, None]

net = DiffusionUNet(1, args.base, (1, 2, 2))
if dev:
    net.cuda()
params = net.parameters()
opt = p.Adam(params, args.lr)
ema = EMA(params, 0.999)
ddpm = DDPM(net, NoiseSchedule(args.T, args.schedule), device=dev)
print("DiffusionUNet: %d parameters, T = %d (%s schedule)" % (net.num_parameters(), args.T, args.schedule))


def to_img(x):
    return (x + 1.0) / 2.0


log = {"args": vars(args), "train": []}
t0, avg = time.time(), None
for step in range(1, args.steps + 1):
    opt.lr = args.lr * min(1.0, step / 200)
    loss = ddpm.loss(x_train[rng.randint(0, len(x_train), args.batch)], rng=rng)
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
    if step % 2000 == 0 or step == args.steps:
        with ema.applied():
            x = ddpm.sample(16, (1, 32, 32), "ddim", steps=50, rng=np.random.RandomState(1))
        p.datasets.save_image_grid(to_img(x), os.path.join(args.out, "progress_%05d.png" % step), nrow=8)

log["seconds"] = time.time() - t0
with ema.applied():
    p.save_model(os.path.join(args.out, "unet.safetensors"), params)
    s0 = time.time()
    x = ddpm.sample(64, (1, 32, 32), "ddpm", rng=np.random.RandomState(2))
    log["ddpm_seconds"] = time.time() - s0
    p.datasets.save_image_grid(to_img(x), os.path.join(args.out, "samples_ddpm.png"), nrow=8)
    s0 = time.time()
    x = ddpm.sample(64, (1, 32, 32), "ddim", steps=50, rng=np.random.RandomState(3))
    log["ddim_seconds"] = time.time() - s0
    p.datasets.save_image_grid(to_img(x), os.path.join(args.out, "samples_ddim.png"), nrow=8)
    _, frames = ddpm.sample(8, (1, 32, 32), "ddpm", rng=np.random.RandomState(4), frames=10, clip=1.0)
    strip = np.stack(frames, 1).reshape(-1, 1, 32, 32)          # row = sample, column = time
    p.datasets.save_image_grid(np.clip(to_img(strip), 0, 1), os.path.join(args.out, "denoising.png"), nrow=10)
    many = np.concatenate([ddpm.sample(100, (1, 32, 32), "ddim", steps=50, rng=np.random.RandomState(10 + i))
                           for i in range(5)])
    np.save(os.path.join(args.out, "samples.npy"), to_img(many))
with open(os.path.join(args.out, "log.json"), "w") as f:
    json.dump(log, f)
print("trained in %.0f s; 64 samples: DDPM (1000 steps) %.0f s, DDIM (50 steps) %.0f s"
      % (log["seconds"], log["ddpm_seconds"], log["ddim_seconds"]))
