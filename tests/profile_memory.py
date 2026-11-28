"""GPU memory of one GPT training step, Prometheus against PyTorch, phase by phase.

    PROMETHEUS_MEM_SNAPSHOT=1 python tests/profile_memory.py [--vocab 50257] [--amp bf16]

For each library: memory held after the forward, peak during the forward,
peak during the backward, peak over the optimizer step -- all in bytes asked
for (PyTorch's max_memory_allocated; Prometheus's peak_requested), plus what
the allocator actually holds (Prometheus's size classes, PyTorch's reserved).
With the snapshot on, the largest allocations live at Prometheus's peak.
"""
import argparse
import os
import sys

import numpy as np

os.environ.setdefault("PROMETHEUS_MEM_SNAPSHOT", "1")

ap = argparse.ArgumentParser()
ap.add_argument("--vocab", type=int, default=50257)
ap.add_argument("--embed", type=int, default=256)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--seq", type=int, default=256)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--amp", choices=["none", "bf16"], default="bf16")
ap.add_argument("--fused", action="store_true", help="Prometheus: GPT.forward_loss (no logits) instead of the logits + loss")
ap.add_argument("--all", action="store_true", help="bf16 and float32, full and small vocabulary, each in its own process")
args = ap.parse_args()
if args.all:
    import subprocess
    for extra in (["--amp", "bf16"], ["--amp", "bf16", "--fused"], ["--amp", "none"], ["--amp", "none", "--fused"]):
        print("=" * 70, flush=True)
        subprocess.run([sys.executable, __file__] + extra, check=True)
    sys.exit(0)
import prometheus as p  # noqa: E402
MB = 2 ** 20
V, S, B = args.vocab, args.seq, args.batch
rng = np.random.default_rng(0)
x_np = rng.integers(0, V, (B, S))
y_np = rng.integers(0, V, (B, S))
print("GPT vocab %d, embed %d, %d layers, batch %d x %d, %s%s; logits %.0f MB in float32"
      % (V, args.embed, args.layers, B, S, args.amp, ", Prometheus fused (forward_loss)" if args.fused else "",
         B * S * V * 4 / MB))


def prometheus():
    m = p.GPT(V, S, args.embed, args.heads, args.layers)
    m.cuda()
    params = m.parameters()
    opt = p.AdamW(params, 1e-3, 0.9, 0.95, 1e-8, 0.1)
    x = p.Tensor(list(x_np.shape), x_np.reshape(-1).astype(np.float64).tolist(), p.int64).cuda()
    y = p.Tensor([x_np.size], y_np.reshape(-1).astype(np.float64).tolist(), p.int64).cuda()
    amp = p.bfloat16 if args.amp == "bf16" else None
    st = lambda: p.cuda_memory_stats()  # noqa: E731
    out = {}
    for it in range(3):
        p.cuda_synchronize()
        p.cuda_reset_peak_memory()
        base = st()["in_use"]
        if amp is not None:
            with p.autocast(amp):
                loss = m.forward_loss(x, y) if args.fused else p.cross_entropy_sparse_seq(m.forward(x), y)
        else:
            loss = m.forward_loss(x, y) if args.fused else p.cross_entropy_sparse_seq(m.forward(x), y)
        p.cuda_synchronize()
        s = st()
        fwd_held, fwd_peak = s["in_use"], s["peak_requested"]
        p.cuda_reset_peak_memory()
        loss.backward()
        p.cuda_synchronize()
        s = st()
        bwd_peak, bwd_block_peak = s["peak_requested"], s["peak"]
        snap = p.cuda_peak_snapshot()
        p.cuda_reset_peak_memory()
        p.clip_grad_norm(params, 1.0, return_norm=False)
        opt.step()
        opt.zero_grad()
        del loss
        p.cuda_synchronize()
        s = st()
        out = dict(start=base, fwd_held=fwd_held, fwd_peak=fwd_peak, bwd_peak=bwd_peak,
                   opt_peak=s["peak_requested"], held_by_allocator=bwd_block_peak,
                   cached=s["cached"], snap=snap)
    return out


def torch_side():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    E, H, L = args.embed, args.heads, args.layers

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(E), nn.LayerNorm(E)
            self.q, self.k, self.v, self.o = (nn.Linear(E, E, bias=False) for _ in range(4))
            self.f1, self.f2 = nn.Linear(E, 4 * E), nn.Linear(4 * E, E)

        def forward(self, x):
            b, s, e = x.shape
            y = self.n1(x)
            q, k, v = (mm(y).view(b, s, H, e // H).transpose(1, 2) for mm in (self.q, self.k, self.v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, s, e)
            x = x + self.o(y)
            return x + self.f2(F.gelu(self.f1(self.n2(x)), approximate="tanh"))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok, self.pos = nn.Embedding(V, E), nn.Embedding(S, E)
            self.blocks = nn.ModuleList(Block() for _ in range(L))
            self.ln = nn.LayerNorm(E)

        def forward(self, i):
            x = self.tok(i) + self.pos(torch.arange(i.shape[1], device=i.device))
            for b in self.blocks:
                x = b(x)
            return self.ln(x) @ self.tok.weight.t()

    m = GPT().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    x = torch.tensor(x_np, device="cuda")
    y = torch.tensor(y_np, device="cuda")
    c = torch.cuda
    out = {}
    for it in range(3):
        c.synchronize()
        c.reset_peak_memory_stats()
        base = c.memory_allocated()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16"):
            logits = m(x)
        loss = F.cross_entropy(logits.float().view(-1, V), y.view(-1))
        del logits
        c.synchronize()
        fwd_held, fwd_peak = c.memory_allocated(), c.max_memory_allocated()
        c.reset_peak_memory_stats()
        loss.backward()
        c.synchronize()
        bwd_peak, reserved = c.max_memory_allocated(), c.max_memory_reserved()
        c.reset_peak_memory_stats()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        del loss
        c.synchronize()
        out = dict(start=base, fwd_held=fwd_held, fwd_peak=fwd_peak, bwd_peak=bwd_peak,
                   opt_peak=c.max_memory_allocated(), held_by_allocator=reserved, cached=0, snap=[])
    return out


P = prometheus()
T = torch_side()
print("\nMB (bytes asked for)          Prometheus   PyTorch")
for k, label in [("start", "held before the step"), ("fwd_held", "held after the forward"),
                 ("fwd_peak", "peak in the forward"), ("bwd_peak", "peak in the backward"),
                 ("opt_peak", "peak in clip + AdamW"), ("held_by_allocator", "allocator's peak (blocks)")]:
    print("  %-28s %9.0f %9.0f" % (label, P[k] / MB, T[k] / MB))
if P["snap"]:
    print("\nPrometheus: largest allocations live at the peak (MB):")
    print("  " + ", ".join("%.0f" % (b / MB) for b in P["snap"][:24]))
    print("  %d allocations, %.0f MB in total; under 1 MB: %.0f MB"
          % (len(P["snap"]), sum(P["snap"]) / MB, sum(b for b in P["snap"] if b < MB) / MB))
