"""Speed and memory of a 1B GPT training step, by configuration.

    python tests/bench_1b_step.py                 # A100 80 GB

For each (micro-batch, fused output loss): tokens/s over a few steps,
the step's peak in requested bytes and the allocator's peak in blocks.
"""
import time

import numpy as np
import prometheus as p

V, S, E, H, L = 50257, 1024, 2048, 16, 18
rng = np.random.default_rng(0)


def T(a):
    return p.Tensor(list(a.shape), a.reshape(-1).astype(np.float64).tolist(), p.int64).cuda()


def run(micro, fused, steps=4):
    p.Tensor.manual_seed(1)
    m = p.GPT(V, S, E, H, L, 0, True)
    m.cuda()
    params = m.parameters()
    opt = p.AdamW(params, 3e-4, 0.9, 0.95, 1e-8, 0.1)
    x = T(rng.integers(0, V, (micro, S)))
    y = T(rng.integers(0, V, micro * S))

    def step():
        with p.autocast(p.bfloat16):
            loss = m.forward_loss(x, y) if fused else p.cross_entropy_sparse_seq(m.forward(x), y)
        loss.backward()
        p.clip_grad_norm(params, 1.0, return_norm=False)
        opt.step()
        opt.zero_grad()
        return loss

    try:
        step()
        step()
        p.cuda_synchronize()
        p.cuda_reset_peak_memory()
        t0 = time.perf_counter()
        for _ in range(steps):
            loss = step()
        loss.item()
        dt = (time.perf_counter() - t0) / steps
        s = p.cuda_memory_stats()
        tps = micro * S / dt
        print("micro %2d  %-8s %7.0f tok/s  MFU %4.1f%%  peak %5.1f GB requested, %5.1f GB in blocks"
              % (micro, "fused" if fused else "logits", tps, 100 * 6 * 1.009e9 * tps / 312e12,
                 s["peak_requested"] / 2 ** 30, s["peak"] / 2 ** 30), flush=True)
    except RuntimeError as e:
        print("micro %2d  %-8s %s" % (micro, "fused" if fused else "logits", str(e)[:90]), flush=True)
    del m, opt, params
    p.cuda_empty_cache()


print("1B GPT (embed %d, %d layers, context %d, RoPE), bf16, AdamW; %s" % (E, L, S, p.cuda_status()))
for micro, fused in ((8, False), (8, True), (16, True), (24, True)):
    run(micro, fused)
