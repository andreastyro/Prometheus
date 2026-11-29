"""Where a 1B GPT training step's time goes, and what PyTorch gets on the same step.

    modal run tests/modal_gpu.py --gpu A100-80GB --no-bench --no-suites --script tests/profile_1b_step.py

The pretraining configuration (embed 2048, 16 heads, 18 layers, context 1024,
RoPE, micro-batch 8, bf16, fused output loss, AdamW). Prints:
  - the step's wall time, tokens/s and MFU;
  - GPU busy time (the kernels' own time) against the wall: the rest is the GPU
    waiting on the host (launches, Python, synchronisation);
  - the GPU time by category and the slowest kernels;
  - PyTorch eager and torch.compile on the same model, for the reachable target.
"""
import re
import sys
import time

import numpy as np
import prometheus as p

V, S, E, H, L, MICRO = 50257, 1024, 2048, 16, 18, 8
PEAK = 312e12                                   # A100 bf16 dense
N_PARAMS = 1.009e9
rng = np.random.default_rng(0)


def mfu(tps):
    return 100 * 6 * N_PARAMS * tps / PEAK


def T(a):
    return p.Tensor(list(a.shape), a.reshape(-1).astype(np.float64).tolist(), p.int64).cuda()


def prometheus_step():
    p.Tensor.manual_seed(1)
    m = p.GPT(V, S, E, H, L, 0, True)
    m.cuda()
    params = m.parameters()
    opt = p.AdamW(params, 3e-4, 0.9, 0.95, 1e-8, 0.1)
    x = T(rng.integers(0, V, (MICRO, S)))
    y = T(rng.integers(0, V, MICRO * S))

    def step():
        with p.autocast(p.bfloat16):
            loss = m.forward_loss(x, y)
        loss.backward()
        p.clip_grad_norm(params, 1.0, return_norm=False)
        opt.step()
        opt.zero_grad()
        return loss

    for _ in range(3):
        step()
    p.cuda_synchronize()

    # wall time, unprofiled
    n = 5
    t0 = time.perf_counter()
    for _ in range(n):
        loss = step()
    loss.item()
    wall = (time.perf_counter() - t0) / n
    tps = MICRO * S / wall
    print("\n== Prometheus: %.1f ms a micro-step, %.0f tok/s, MFU %.1f%%" % (1e3 * wall, tps, mfu(tps)))

    # the host's share: time to issue one step without waiting for the GPU
    p.cuda_synchronize()
    p.cuda_reset_launch_counts()
    t0 = time.perf_counter()
    loss = step()
    issue = time.perf_counter() - t0
    loss.item()
    print("launches a step: %s; host time to issue it %.1f ms" % (p.cuda_launch_counts(), 1e3 * issue))

    # the host time by phase, never waiting on purpose: a phase far slower than
    # its launches is blocked on the GPU (an implicit synchronisation)
    p.cuda_synchronize()
    marks = [("start", time.perf_counter())]
    with p.autocast(p.bfloat16):
        loss = m.forward_loss(x, y)
    marks.append(("forward", time.perf_counter()))
    loss.backward()
    marks.append(("backward", time.perf_counter()))
    p.clip_grad_norm(params, 1.0, return_norm=False)
    marks.append(("clip", time.perf_counter()))
    opt.step()
    marks.append(("optimizer", time.perf_counter()))
    opt.zero_grad()
    marks.append(("zero_grad", time.perf_counter()))
    loss.item()
    marks.append(("wait for GPU", time.perf_counter()))
    print("host time by phase: " + ", ".join("%s %.1f ms" % (marks[i][0], 1e3 * (marks[i][1] - marks[i - 1][1]))
                                              for i in range(1, len(marks))))

    # GPU time per kernel
    p.cuda_profile(True)
    p.cuda_profile_reset()
    n = 2
    for _ in range(n):
        loss = step()
    loss.item()
    rows = p.cuda_profile_entries()
    p.cuda_profile(False)
    busy = sum(r[1] for r in rows) / n
    print("GPU busy %.1f ms of %.1f ms wall (%.0f%%); idle %.1f ms"
          % (busy, 1e3 * wall, 100 * busy / (1e3 * wall), 1e3 * wall - busy))

    cats = {}
    for name, ms, calls in rows:
        k = category(name)
        c = cats.setdefault(k, [0.0, 0])
        c[0] += ms / n
        c[1] += calls // n
    print("\nby category (ms a step, share of GPU time, calls):")
    for k, (ms, calls) in sorted(cats.items(), key=lambda kv: -kv[1][0]):
        print("  %-22s %8.1f ms %5.1f%% %6d" % (k, ms, 100 * ms / busy, calls))

    print("\nslowest 40 (ms a step):")
    for name, ms, calls in rows[:40]:
        print("  %-60s %8.2f ms %5.1f%% %5d calls" % (name[:60], ms / n, 100 * ms / n / busy, calls // n))
    del m, opt, params
    p.cuda_empty_cache()


def category(name):
    s = name.lower()
    if re.search(r"gemm|sgemm|cublas", s):
        # the output layer's products are the vocab-sized ones
        return "matmul (output layer)" if str(V) in s else "matmul"
    for key, cat in (("attention", "attention"), ("flash", "attention"), ("softmax", "attention"),
                     ("rope", "rope"), ("rotary", "rope"), ("norm", "layer norm"),
                     ("cross_entropy", "loss"), ("adam", "optimizer"), ("clip", "grad clip"),
                     ("gelu", "gelu"), ("copy", "copies / casts"), ("cast", "copies / casts"),
                     ("convert", "copies / casts"), ("transpose", "copies / casts"), ("fill", "fill / zero"),
                     ("zero", "fill / zero"), ("reduce", "reductions"), ("sum", "reductions")):
        if key in s:
            return cat
    return "elementwise / other"


def torch_reference():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        print("no torch")
        return

    class Rope(nn.Module):
        def __init__(self, d, s):
            super().__init__()
            inv = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))
            f = torch.outer(torch.arange(s).float(), inv)
            self.register_buffer("cos", f.cos()[None, None], persistent=False)
            self.register_buffer("sin", f.sin()[None, None], persistent=False)

        def forward(self, x):
            x1, x2 = x[..., ::2], x[..., 1::2]
            c, s = self.cos[:, :, :x.shape[2]], self.sin[:, :, :x.shape[2]]
            return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(E), nn.LayerNorm(E)
            self.qkv, self.proj = nn.Linear(E, 3 * E), nn.Linear(E, E)
            self.fc, self.out = nn.Linear(E, 4 * E), nn.Linear(4 * E, E)
            self.rope = Rope(E // H, S)

        def forward(self, x):
            b, s, _ = x.shape
            q, k, v = self.qkv(self.ln1(x)).view(b, s, 3, H, E // H).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(self.rope(q), self.rope(k), v, is_causal=True)
            x = x + self.proj(a.transpose(1, 2).reshape(b, s, E))
            return x + self.out(F.gelu(self.fc(self.ln2(x)), approximate="tanh"))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, E)
            self.blocks = nn.ModuleList(Block() for _ in range(L))
            self.ln = nn.LayerNorm(E)

        def forward(self, x, y):
            h = self.emb(x)
            for b in self.blocks:
                h = b(h)
            logits = self.ln(h) @ self.emb.weight.t()
            return F.cross_entropy(logits.view(-1, V).float(), y)

    torch.backends.cuda.matmul.allow_tf32 = True
    x = torch.randint(0, V, (MICRO, S), device="cuda")
    y = torch.randint(0, V, (MICRO * S,), device="cuda")
    for label, comp in (("eager", False), ("torch.compile", True)):
        torch.manual_seed(1)
        m = Model().cuda()
        decay = [q for q in m.parameters() if q.dim() >= 2]
        rest = [q for q in m.parameters() if q.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
                                lr=3e-4, betas=(0.9, 0.95), fused=True)
        f = torch.compile(m) if comp else m

        def step():
            with torch.autocast("cuda", torch.bfloat16):
                loss = f(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            return loss

        try:
            for _ in range(3):
                step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            n = 5
            t0 = time.perf_counter()
            for _ in range(n):
                step()
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) / n
            tps = MICRO * S / wall
            print("== PyTorch %-14s %.1f ms a micro-step, %.0f tok/s, MFU %.1f%%, peak %.1f GB"
                  % (label, 1e3 * wall, tps, mfu(tps), torch.cuda.max_memory_allocated() / 2 ** 30))
        except Exception as e:      # noqa: BLE001
            print("== PyTorch %s failed: %s" % (label, str(e)[:200]))
        del m, opt, f
        torch.cuda.empty_cache()


print("1B GPT (embed %d, %d heads, %d layers, context %d, RoPE), micro-batch %d, bf16; %s"
      % (E, H, L, S, MICRO, p.cuda_status()), flush=True)
print("attention backend:", p.get_attention_backend())
prometheus_step()
sys.stdout.flush()
if "--no-torch" not in sys.argv:
    torch_reference()
