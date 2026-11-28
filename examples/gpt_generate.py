"""Generate text from a GPT trained by train_gpt_compare.py (saved with p.save_model).

    python examples/gpt_generate.py build/runs/a100/wikitext2/gpt_prometheus.safetensors
    python examples/gpt_generate.py MODEL --prompt "The history of" --tokens 200 --temperature 0.8

The model's shape must match training (defaults: embed 256, 4 heads, 4 layers, context 256).
Uses the KV cache: each new token costs one position, not the whole context.
"""
import argparse
import time

import numpy as np
import prometheus as p
import tiktoken

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--prompt", default="The history of")
ap.add_argument("--tokens", type=int, default=150)
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--top-k", type=int, default=40)
ap.add_argument("--embed", type=int, default=256)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--seq", type=int, default=256)
ap.add_argument("--rope", action="store_true", help="the model uses RoPE (pretrain_gpt.py models do)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

enc = tiktoken.get_encoding("gpt2")
model = p.GPT(enc.n_vocab, args.seq, args.embed, args.heads, args.layers, 0, args.rope)
saved = p.load_model(args.model)
params = model.parameters()
assert len(saved) == len(params), "the file has %d tensors, the model %d: check --embed / --heads / --layers" \
    % (len(saved), len(params))
for dst, src in zip(params, saved):
    dst.copy_from(src)
p.set_grad_enabled(False)

rng = np.random.default_rng(args.seed)
ids = enc.encode_ordinary(args.prompt)
cache = model.make_kv_cache()
for t in ids[:-1]:                                  # prime the cache with the prompt
    model.forward_cached(int(t), cache)

out, nxt, t0 = list(ids), ids[-1], time.perf_counter()
for _ in range(args.tokens):
    if cache.past_len >= args.seq - 1:              # the context is full
        break
    z = np.array(model.forward_cached(int(nxt), cache).data, dtype=np.float64) / args.temperature
    top = np.argpartition(z, -args.top_k)[-args.top_k:]
    w = np.exp(z[top] - z[top].max())
    nxt = int(top[rng.choice(len(top), p=w / w.sum())])
    out.append(nxt)
dt = time.perf_counter() - t0

print(enc.decode(out))
print("\n(%d tokens in %.2f s, %.0f tokens/s, CPU)" % (len(out) - len(ids), dt, (len(out) - len(ids)) / dt))
