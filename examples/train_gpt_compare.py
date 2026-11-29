"""Train the same GPT with Prometheus and with PyTorch, head to head.

Both start from the same weights (Prometheus initialises, PyTorch copies
them), read the same batches in the same order, and use the same optimiser
(AdamW), learning-rate schedule (warm-up, cosine), gradient clipping and
precision. Each logs training and validation loss, tokens/s and peak memory,
and writes a JSON log; the end prints the two side by side.

    python examples/train_gpt_compare.py --steps 2000                 # both, on the GPU
    python examples/train_gpt_compare.py --smoke                       # a few steps, CPU
    python examples/train_gpt_compare.py --lib prometheus --amp bf16   # one of them

Default model (GPT-2 tokenizer, vocab 50257): embed 256, 4 heads, 4 layers,
context 256 -- about 16M parameters, most of them the tied token embedding.
Data: a text file (--data), else Tiny Shakespeare, downloaded once.
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.request

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--lib", choices=["both", "prometheus", "torch"], default="both")
ap.add_argument("--device", choices=["cuda", "cpu"], default=None, help="default: cuda when available")
ap.add_argument("--data", help="a UTF-8 text file, or a folder with train.txt and valid.txt (e.g. data/wikitext-2); default: Tiny Shakespeare")
ap.add_argument("--data-url", help="download the text from here instead (e.g. TinyStories)")
ap.add_argument("--data-mb", type=float, default=0, help="with --data-url: only the first this-many MB")
ap.add_argument("--save", action="store_true", help="save both trained models (and a text sample from each)")
ap.add_argument("--sample-tokens", type=int, default=120)
ap.add_argument("--embed", type=int, default=256)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--seq", type=int, default=256)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--weight-decay", type=float, default=0.1)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--amp", choices=["none", "bf16"], default="none")
ap.add_argument("--compile", action="store_true", help="PyTorch's model and loss under torch.compile (compile time counts in the wall time)")
ap.add_argument("--eval-every", type=int, default=200)
ap.add_argument("--eval-batches", type=int, default=20)
ap.add_argument("--log-every", type=int, default=50)
ap.add_argument("--seed", type=int, default=1337)
ap.add_argument("--out", default="runs", help="folder for the logs, the data cache and the shared initial weights")
ap.add_argument("--smoke", action="store_true", help="a tiny model for a few steps on the CPU: checks the pipeline")
args = ap.parse_args()
if args.smoke:
    args.embed, args.heads, args.layers, args.seq, args.batch = 64, 4, 2, 64, 4
    args.steps, args.warmup, args.eval_every, args.eval_batches, args.log_every = 40, 5, 20, 3, 10
    args.device = args.device or "cpu"
os.makedirs(args.out, exist_ok=True)


# ── data: tokens, a train / validation split, the batch order ──────────────
def encode(text):
    try:
        import tiktoken
    except ImportError:
        print("(tiktoken not installed: bytes as tokens)")
        return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
    enc = tiktoken.get_encoding("gpt2")
    # in parallel, by chunks of lines (tiktoken releases the GIL)
    lines = text.splitlines(keepends=True)
    chunks = ["".join(lines[i:i + 20000]) for i in range(0, len(lines), 20000)]
    return np.fromiter((t for c in enc.encode_ordinary_batch(chunks, num_threads=8) for t in c), dtype=np.int64)


def tokens():
    """(train, validation) token ids."""
    if args.data and os.path.isdir(args.data):           # the dataset's own split
        parts = [encode(open(os.path.join(args.data, f), encoding="utf-8").read())
                 for f in ("train.txt", "valid.txt")]
        return parts[0], parts[1]
    tag = "url%d" % int(args.data_mb) if args.data_url else ("custom" if args.data else "shakespeare")
    cache = os.path.join(args.out, "tokens_%s.npy" % tag)
    if os.path.exists(cache) and not args.data:
        ids = np.load(cache)
        return ids[:int(0.9 * len(ids))], ids[int(0.9 * len(ids)):]
    if args.data_url:
        req = urllib.request.Request(args.data_url)
        if args.data_mb:
            req.add_header("Range", "bytes=0-%d" % int(args.data_mb * 2 ** 20))
        t0 = time.time()
        with urllib.request.urlopen(req) as r:
            raw = r.read()
        text = raw.decode("utf-8", errors="ignore")
        text = text[:text.rfind("\n") + 1] if args.data_mb else text      # no half line at the cut
        print("downloaded %.0f MB in %.0f s" % (len(raw) / 2 ** 20, time.time() - t0), flush=True)
    elif args.data:
        text = open(args.data, encoding="utf-8").read()
    else:
        path = os.path.join(args.out, "tinyshakespeare.txt")
        if not os.path.exists(path):
            url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
            urllib.request.urlretrieve(url, path)
        text = open(path, encoding="utf-8").read()
    ids = encode(text)
    np.save(cache, ids)
    return ids[:int(0.9 * len(ids))], ids[int(0.9 * len(ids)):]


train_ids, val_ids = tokens()
VOCAB = 50257 if train_ids.max() > 255 else 256


def batches(data, n, seed):
    """n batches of (inputs, targets), [batch, seq] each: the same for both libraries."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        starts = rng.integers(0, len(data) - args.seq - 1, args.batch)
        x = np.stack([data[s:s + args.seq] for s in starts])
        y = np.stack([data[s + 1:s + args.seq + 1] for s in starts])
        yield x, y


def lr_at(step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * t)))


# ── the shared starting point: Prometheus initialises, the weights are saved ─
import prometheus as p  # noqa: E402

dev = args.device or ("cuda" if p.cuda_available() else "cpu")
p.Tensor.manual_seed(args.seed)
init_model = p.GPT(VOCAB, args.seq, args.embed, args.heads, args.layers)
init = [np.array(t.numpy()).reshape(t.shape) for t in init_model.parameters()]
n_params = sum(int(np.prod(a.shape)) for a in init)
print("model: vocab %d, embed %d, %d heads, %d layers, context %d -- %.1fM parameters; %d train / %d val tokens"
      % (VOCAB, args.embed, args.heads, args.layers, args.seq, n_params / 1e6, len(train_ids), len(val_ids)))
print("device %s, batch %d x %d, %d steps, AdamW lr %g, %s" % (dev, args.batch, args.seq, args.steps, args.lr,
                                                                 "bf16 autocast" if args.amp == "bf16" else "float32"))


# ── Prometheus ──────────────────────────────────────────────────────────────
def run_prometheus():
    p.Tensor.manual_seed(args.seed)
    model = p.GPT(VOCAB, args.seq, args.embed, args.heads, args.layers)
    if dev == "cuda":
        model.cuda()
    params = model.parameters()
    opt = p.AdamW(params, args.lr, 0.9, 0.95, 1e-8, args.weight_decay)
    amp = p.bfloat16 if args.amp == "bf16" else None

    def T(a, flat=False):
        t = p.Tensor([a.size] if flat else list(a.shape), a.reshape(-1).astype(np.float64).tolist(), p.int64)
        return t.cuda() if dev == "cuda" else t

    def loss_of(x, y):
        # the output layer and the loss fused: the [tokens, vocab] logits never exist
        if amp is not None:
            with p.autocast(amp):
                return model.forward_loss(T(x), T(y, True))
        return model.forward_loss(T(x), T(y, True))

    def sync():
        if dev == "cuda":
            p.cuda_synchronize()

    def evaluate():
        p.set_grad_enabled(False)
        try:
            return float(np.mean([loss_of(x, y).item() for x, y in batches(val_ids, args.eval_batches, 7)]))
        finally:
            p.set_grad_enabled(True)

    def step(i, x, y):
        opt.lr = lr_at(i)
        opt.zero_grad()
        loss = loss_of(x, y)
        loss.backward()
        p.clip_grad_norm(params, args.clip, return_norm=False)
        opt.step()
        return loss

    def peak_mb():
        # bytes requested, as torch.cuda.max_memory_allocated counts them
        return p.cuda_memory_stats()["peak_requested"] / 2 ** 20 if dev == "cuda" else float("nan")

    def next_logits(ctx):
        p.set_grad_enabled(False)
        try:
            out = model.forward(T(np.array([ctx[-args.seq:]], dtype=np.int64)))
            return np.array(out.to(p.float32).numpy()).reshape(-1, VOCAB)[-1]
        finally:
            p.set_grad_enabled(True)

    def save(path):
        p.save_model(path + ".safetensors", params)
        return path + ".safetensors"

    return train("prometheus", step, evaluate, sync, peak_mb, next_logits, save)


# ── PyTorch: the same model, its weights copied from Prometheus's ───────────
def run_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    E, H, L, S = args.embed, args.heads, args.layers, args.seq
    device = torch.device(dev)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(E), nn.LayerNorm(E)
            self.q, self.k, self.v, self.o = (nn.Linear(E, E, bias=False) for _ in range(4))
            self.f1, self.f2 = nn.Linear(E, 4 * E), nn.Linear(4 * E, E)

        def forward(self, x):
            b, s, e = x.shape
            y = self.n1(x)
            q, k, v = (m(y).view(b, s, H, e // H).transpose(1, 2) for m in (self.q, self.k, self.v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, s, e)
            x = x + self.o(y)
            return x + self.f2(F.gelu(self.f1(self.n2(x)), approximate="tanh"))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok, self.pos = nn.Embedding(VOCAB, E), nn.Embedding(S, E)
            self.blocks = nn.ModuleList(Block() for _ in range(L))
            self.ln = nn.LayerNorm(E)

        def forward(self, i):
            x = self.tok(i) + self.pos(torch.arange(i.shape[1], device=i.device))
            for b in self.blocks:
                x = b(x)
            return self.ln(x) @ self.tok.weight.t()          # tied to the token embedding

    model = GPT()
    # Prometheus's parameter order: tok, pos; per block W_q W_k W_v W_o ([in, out]),
    # norm1 gamma / beta, norm2 gamma / beta, ff1 W / b, ff2 W / b; final norm gamma / beta
    it = iter(init)
    with torch.no_grad():
        model.tok.weight.copy_(torch.tensor(next(it)))
        model.pos.weight.copy_(torch.tensor(next(it)))
        for b in model.blocks:
            for lin in (b.q, b.k, b.v, b.o):
                lin.weight.copy_(torch.tensor(next(it)).t())
            b.n1.weight.copy_(torch.tensor(next(it))); b.n1.bias.copy_(torch.tensor(next(it)))
            b.n2.weight.copy_(torch.tensor(next(it))); b.n2.bias.copy_(torch.tensor(next(it)))
            b.f1.weight.copy_(torch.tensor(next(it)).t()); b.f1.bias.copy_(torch.tensor(next(it)))
            b.f2.weight.copy_(torch.tensor(next(it)).t()); b.f2.bias.copy_(torch.tensor(next(it)))
        model.ln.weight.copy_(torch.tensor(next(it))); model.ln.bias.copy_(torch.tensor(next(it)))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                            weight_decay=args.weight_decay)
    amp = args.amp == "bf16"

    def T(a):
        return torch.tensor(a, device=device)

    def model_loss(i, t):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            logits = model(i)
        return F.cross_entropy(logits.float().view(-1, VOCAB), t.view(-1))

    # compiled together, the output layer and the loss can fuse
    fused_loss = torch.compile(model_loss) if args.compile else model_loss

    def loss_of(x, y):
        return fused_loss(T(x), T(y))

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def evaluate():
        with torch.no_grad():
            return float(np.mean([loss_of(x, y).item() for x, y in batches(val_ids, args.eval_batches, 7)]))

    def step(i, x, y):
        for g in opt.param_groups:
            g["lr"] = lr_at(i)
        opt.zero_grad(set_to_none=True)
        loss = loss_of(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        return loss

    def peak_mb():
        return torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else float("nan")

    def next_logits(ctx):
        with torch.no_grad():
            out = model(T(np.array([ctx[-args.seq:]], dtype=np.int64)))
        return out.float()[0, -1].cpu().numpy()

    def save(path):
        torch.save(model.state_dict(), path + ".pt")
        return path + ".pt"

    return train("torch.compile" if args.compile else "torch", step, evaluate, sync, peak_mb, next_logits, save)


# ── the loop both share ─────────────────────────────────────────────────────
def sample(next_logits, n, seed):
    """n tokens after a fixed prompt, temperature 0.8, top-40: the same random draws for both."""
    rng = np.random.default_rng(seed)
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2") if VOCAB == 50257 else None
    except ImportError:
        enc = None
    prompt = "Once upon a time"
    ctx = list(enc.encode_ordinary(prompt)) if enc else list(prompt.encode())
    for _ in range(n):
        z = next_logits(ctx).astype(np.float64) / 0.8
        top = np.argpartition(z, -40)[-40:]
        w = np.exp(z[top] - z[top].max())
        ctx.append(int(top[rng.choice(len(top), p=w / w.sum())]))
    return enc.decode(ctx) if enc else bytes(ctx).decode("utf-8", errors="replace")


def train(name, step, evaluate, sync, peak_mb, next_logits=None, save=None):
    print("\n== %s ==" % name, flush=True)
    log = {"lib": name, "train": [], "val": [], "args": vars(args), "params": n_params}
    t_start = time.perf_counter()
    t_mark, tokens_mark = t_start, 0
    log["val"].append((0, evaluate()))
    print("step %5d  val %.4f" % (0, log["val"][-1][1]), flush=True)
    t_start = t_mark = time.perf_counter()
    for i, (x, y) in enumerate(batches(train_ids, args.steps, args.seed)):
        loss = step(i, x, y)
        tokens_mark += x.size
        if (i + 1) % args.log_every == 0 or i + 1 == args.steps:
            value = loss.item()                       # one sync per log line, not per step
            now = time.perf_counter()
            tps = tokens_mark / (now - t_mark)
            log["train"].append((i + 1, value, tps))
            print("step %5d  train %.4f  %8.0f tokens/s" % (i + 1, value, tps), flush=True)
            t_mark, tokens_mark = time.perf_counter(), 0
        if (i + 1) % args.eval_every == 0 or i + 1 == args.steps:
            log["val"].append((i + 1, evaluate()))
            print("step %5d  val %.4f" % (i + 1, log["val"][-1][1]), flush=True)
            t_mark = time.perf_counter()
    sync()
    log["seconds"] = time.perf_counter() - t_start
    log["peak_mb"] = peak_mb()
    if args.save and save is not None:
        log["saved"] = save(os.path.join(args.out, "gpt_%s" % name))
        print("saved %s" % log["saved"], flush=True)
    if args.save and next_logits is not None:
        log["sample"] = sample(next_logits, args.sample_tokens, 99)
        print("sample:\n%s\n" % log["sample"], flush=True)
    with open(os.path.join(args.out, "%s.json" % name), "w") as f:
        json.dump(log, f)
    return log


logs = []
if args.lib in ("both", "prometheus"):
    logs.append(run_prometheus())
if args.lib in ("both", "torch"):
    logs.append(run_torch())

print("\n| | final train | final val | best val | tokens/s (median) | wall s | peak MB |")
print("|---|---|---|---|---|---|---|")
for lg in logs:
    tps = sorted(t for _, _, t in lg["train"][1:]) or [lg["train"][0][2]]
    print("| %s | %.4f | %.4f | %.4f | %.0f | %.1f | %.0f |"
          % (lg["lib"], lg["train"][-1][1], lg["val"][-1][1], min(v for _, v in lg["val"]),
             tps[len(tps) // 2], lg["seconds"], lg["peak_mb"]))
if len(logs) == 2:
    d0 = abs(logs[0]["val"][0][1] - logs[1]["val"][0][1])
    print("\nstarting validation loss differs by %.2e (same weights: should be ~1e-5)" % d0)
sys.exit(0)
