"""Pretrain a GPT on FineWeb in resumable sessions.

    python examples/pretrain_gpt.py --out ckpt --data shards --hours 7      # train for 7 h, then save
    python examples/pretrain_gpt.py --out ckpt --data shards --hours 7      # continues where it stopped
    python examples/pretrain_gpt.py --out ckpt --data shards --decay 2000   # the final cool-down

Each session loads the last checkpoint (weights, both AdamW states, the data
position, the step), trains until its time budget, and saves -- also every
--save-minutes, so a crash loses at most that much.

Schedule: warm-up, then a constant learning rate for as long as there is
budget, then --decay N steps of linear decay to 10% (warmup-stable-decay).
Unlike cosine, nothing has to know the total length in advance, so the run
can be extended session by session and cooled down whenever it stops.

Data: FineWeb-10B tokenised with GPT-2's tokenizer, in llm.c's shard format
(a 1 KB header, then uint16 tokens; 100M tokens a shard), downloaded on
demand from Hugging Face into --data. --fake makes a small local shard
from any text, for testing.

Default model (~1.0B parameters): embed 2048, 16 heads, 18 layers, context
1024, RoPE; batch 8 x 1024 tokens, accumulated over 16 micro-batches
(131k tokens a step).
"""
import argparse
import json
import math
import os
import threading
import time
import urllib.request

import numpy as np
import prometheus as p

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, help="checkpoint folder (resumed from when it holds one)")
ap.add_argument("--data", required=True, help="folder for the token shards")
ap.add_argument("--fake", help="build a small shard from this text file instead of downloading FineWeb")
ap.add_argument("--embed", type=int, default=2048)
ap.add_argument("--heads", type=int, default=16)
ap.add_argument("--layers", type=int, default=18)
ap.add_argument("--seq", type=int, default=1024)
ap.add_argument("--micro", type=int, default=8, help="sequences per micro-batch")
ap.add_argument("--accum", type=int, default=16, help="micro-batches per optimizer step")
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--warmup", type=int, default=500)
ap.add_argument("--decay", type=int, default=0, help="this session: decay the learning rate over N steps, then stop")
ap.add_argument("--weight-decay", type=float, default=0.1)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--hours", type=float, default=1.0, help="this session's time budget")
ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps in total (0: no limit)")
ap.add_argument("--save-minutes", type=float, default=30)
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--eval-batches", type=int, default=16)
ap.add_argument("--log-every", type=int, default=10)
ap.add_argument("--device", choices=["cuda", "cpu"], default=None)
ap.add_argument("--seed", type=int, default=1337)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
os.makedirs(args.data, exist_ok=True)
t_session = time.time()
dev = args.device or ("cuda" if p.cuda_available() else "cpu")
VOCAB = 50257
HEADER = 256 * 4                      # llm.c: 256 int32 (magic 20240520, version 1, token count, ...)
URL = "https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/main/%s"


# ── data ───────────────────────────────────────────────────────────────────
def shard_name(i, split="train"):
    return "fineweb_%s_%06d.bin" % (split, i)


_fetch_locks = {}
_fetch_guard = threading.Lock()


def fetch(name):
    """The shard's path, downloading it first if needed. One download per shard:
    the training loop reaching a shard the prefetch thread is still fetching
    waits for it (two downloads of one file raced on the rename and crashed a
    session). Retries a failed download."""
    path = os.path.join(args.data, name)
    with _fetch_guard:
        lock = _fetch_locks.setdefault(name, threading.Lock())
    with lock:
        for attempt in range(5):
            if os.path.exists(path):
                return path
            part = "%s.part%d" % (path, threading.get_ident())
            t0 = time.time()
            try:
                urllib.request.urlretrieve(URL % name, part)
                os.replace(part, path)
                print("downloaded %s (%.0f MB, %.0f s)" % (name, os.path.getsize(path) / 2 ** 20, time.time() - t0),
                      flush=True)
            except Exception as e:  # noqa: BLE001
                print("download of %s failed (%s), retrying" % (name, e), flush=True)
                if os.path.exists(part):
                    os.remove(part)
                time.sleep(10 * (attempt + 1))
        if not os.path.exists(path):
            raise RuntimeError("could not download " + name)
    return path


def load_shard(name):
    raw = np.memmap(fetch(name), dtype=np.uint16, mode="r")
    head = np.frombuffer(raw[:HEADER // 2].tobytes(), dtype=np.int32)
    assert head[0] == 20240520, "%s: not an llm.c token shard" % name
    return raw[HEADER // 2:HEADER // 2 + int(head[2])]


def make_fake():
    """One train and one validation shard from a text file (testing)."""
    import tiktoken
    text = open(args.fake, encoding="utf-8").read()
    ids = np.array(tiktoken.get_encoding("gpt2").encode_ordinary(text), dtype=np.uint16)
    cut = int(0.9 * len(ids))
    for name, part in ((shard_name(1), ids[:cut]), (shard_name(0, "val"), ids[cut:])):
        head = np.zeros(256, dtype=np.int32)
        head[:3] = (20240520, 1, len(part))
        with open(os.path.join(args.data, name), "wb") as f:
            f.write(head.tobytes())
            f.write(part.tobytes())
    return 1


N_SHARDS = make_fake() if args.fake else 103     # fineweb_train_000001 .. 000103


class Stream:
    """Contiguous micro-batches through the shards in order; the position is saved in checkpoints."""

    def __init__(self, shard, pos):
        self.shard, self.pos = shard, pos
        self.data = load_shard(shard_name(self.shard))
        self._prefetch()

    def _prefetch(self):                 # the next shard downloads while this one trains
        nxt = self.shard % N_SHARDS + 1
        if nxt != self.shard:
            threading.Thread(target=fetch, args=(shard_name(nxt),), daemon=True).start()

    def next(self):
        need = args.micro * args.seq + 1
        if self.pos + need > len(self.data):
            self.shard = self.shard % N_SHARDS + 1
            self.pos = 0
            self.data = load_shard(shard_name(self.shard))
            print("now on shard %d" % self.shard, flush=True)
            self._prefetch()
        chunk = np.asarray(self.data[self.pos:self.pos + need], dtype=np.int64)
        self.pos += need - 1
        return chunk[:-1].reshape(args.micro, args.seq), chunk[1:].reshape(-1)


def tensor(a):
    t = p.Tensor(list(a.shape), a.reshape(-1).astype(np.float64).tolist(), p.int64)
    return t.cuda() if dev == "cuda" else t


# ── model, optimizers, checkpoint ──────────────────────────────────────────
p.Tensor.manual_seed(args.seed)
model = p.GPT(VOCAB, args.seq, args.embed, args.heads, args.layers, 0, True)
params = model.parameters()
n_params = sum(t.numel() for t in params)
if dev == "cuda":
    model.cuda()
# no weight decay on gains, biases (1-d)
decay = [t for t in params if len(t.shape) >= 2]
no_decay = [t for t in params if len(t.shape) < 2]
opts = [p.AdamW(decay, args.lr, 0.9, 0.95, 1e-8, args.weight_decay),
        p.AdamW(no_decay, args.lr, 0.9, 0.95, 1e-8, 0.0)]

CK = os.path.join(args.out, "checkpoint")
state = {"step": 0, "shard": 1, "pos": 0, "tokens": 0, "hours": 0.0, "decay_start": None, "decay_steps": 0,
         "config": {k: getattr(args, k) for k in ("embed", "heads", "layers", "seq", "micro", "accum")}}
if os.path.exists(os.path.join(CK, "state.json")):
    saved = json.load(open(os.path.join(CK, "state.json")))
    # every setting that defines the model -- heads and context change no parameter
    # shape (RoPE has no position table), so a mismatch would load silently
    for k in ("embed", "heads", "layers", "seq"):
        if saved["config"][k] != getattr(args, k):
            raise SystemExit("the checkpoint is a different model: %s=%s there, %s here (%s)"
                             % (k, saved["config"][k], getattr(args, k), saved["config"]))
    weights = p.load_model(os.path.join(CK, "model.safetensors"))
    for dst, src in zip(params, weights):
        dst.copy_from(src)
    del weights
    for i, o in enumerate(opts):
        o.load_state(os.path.join(CK, "adamw%d.bin" % i))
    state = saved
    print("resumed at step %d (%.2fB tokens, %.1f h trained)" % (state["step"], state["tokens"] / 1e9,
                                                                state["hours"]), flush=True)


def save():
    t0 = time.time()
    tmp = CK + ".tmp"
    os.makedirs(tmp, exist_ok=True)
    p.save_model(os.path.join(tmp, "model.safetensors"), params)
    for i, o in enumerate(opts):
        o.save_state(os.path.join(tmp, "adamw%d.bin" % i))
    state.update(shard=stream.shard, pos=stream.pos)
    json.dump(state, open(os.path.join(tmp, "state.json"), "w"), indent=1)
    if os.path.exists(CK):                     # the old one goes only once the new one is whole
        os.replace(CK, CK + ".old")
    os.replace(tmp, CK)
    if os.path.exists(CK + ".old"):
        import shutil
        shutil.rmtree(CK + ".old", ignore_errors=True)
    print("checkpoint at step %d (%.0f s)" % (state["step"], time.time() - t0), flush=True)


def lr_at(step, decay_start):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    if decay_start is None:
        return args.lr
    f = min(1.0, (step - decay_start) / max(1, args.decay))
    return args.lr * (1.0 - 0.9 * f)


amp = p.bfloat16 if dev == "cuda" else None


def loss_of(x, y):
    # forward_loss: the output layer and the loss fused, the [tokens, vocab]
    # logits never stored (31 vs 35 GB at micro-batch 8)
    if amp is not None:
        with p.autocast(amp):
            return model.forward_loss(tensor(x), tensor(y))
    return model.forward_loss(tensor(x), tensor(y))


val = load_shard(shard_name(0, "val"))


def evaluate():
    p.set_grad_enabled(False)
    try:
        need, losses = args.micro * args.seq + 1, []
        for i in range(args.eval_batches):
            c = np.asarray(val[i * (need - 1):i * (need - 1) + need], dtype=np.int64)
            if len(c) < need:
                break
            losses.append(loss_of(c[:-1].reshape(args.micro, args.seq), c[1:]).item())
        return float(np.mean(losses))
    finally:
        p.set_grad_enabled(True)


def log(rec):
    with open(os.path.join(args.out, "log.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


# ── train ──────────────────────────────────────────────────────────────────
stream = Stream(state["shard"], state["pos"])
# the decay phase is part of the checkpoint: a session that resumes it
# continues the same line down instead of starting it again
if args.decay and state.get("decay_start") is None:
    state["decay_start"], state["decay_steps"] = state["step"], args.decay
if state.get("decay_start") is not None:
    args.decay = state["decay_steps"]
    print("decaying the learning rate: steps %d to %d" % (state["decay_start"], state["decay_start"] + args.decay),
          flush=True)
decay_start = state.get("decay_start")
tokens_per_step = args.micro * args.seq * args.accum
print("model %.3fB parameters (embed %d, %d heads, %d layers, context %d, RoPE); %s; %d tokens a step; "
      "budget %.2f h" % (n_params / 1e9, args.embed, args.heads, args.layers, args.seq, dev, tokens_per_step,
                         args.hours), flush=True)
if state["step"] == 0:
    v = evaluate()
    log({"step": 0, "val": v})
    print("step 0  val %.4f" % v, flush=True)
deadline = t_session + args.hours * 3600 - 300          # five minutes kept for the last save
last_save = time.time()
t_mark, tok_mark, t_hours = time.time(), 0, time.time()
end_step = decay_start + args.decay if decay_start is not None else None
scale = 1.0 / args.accum
while True:
    step = state["step"]
    lr = lr_at(step, decay_start)
    for o in opts:
        o.lr = lr
    losses = []
    at = (stream.shard, stream.pos)
    try:
        for _ in range(args.accum):
            x, y = stream.next()
            loss = loss_of(x, y)
            (loss * scale).backward()
            losses.append(loss.detach())     # the value only: holding `loss` would keep its whole graph
            del loss
    except RuntimeError as e:
        if "out of GPU memory" not in str(e) or args.micro == 1:
            raise
        # same tokens a step in smaller pieces; this step again from its first micro-batch
        args.micro //= 2
        args.accum *= 2
        scale = 1.0 / args.accum
        losses, loss = [], None
        for o in opts:
            o.zero_grad()
        if stream.shard != at[0]:
            stream.shard, stream.data = at[0], load_shard(shard_name(at[0]))
        stream.pos = at[1]
        p.cuda_empty_cache()
        print("out of memory: now %d x %d sequences a step" % (args.accum, args.micro), flush=True)
        continue
    norm = p.clip_grad_norm(params, args.clip)
    for o in opts:
        o.step()
        o.zero_grad()
    state["step"] = step + 1
    state["tokens"] += tokens_per_step
    tok_mark += tokens_per_step
    now = time.time()
    state["hours"] += (now - t_hours) / 3600
    t_hours = now
    if state["step"] % args.log_every == 0:
        train = float(np.mean([l.item() for l in losses]))      # one sync per log line
        tps = tok_mark / (time.time() - t_mark)
        mfu = 6 * n_params * tps / 312e12 if dev == "cuda" else 0
        mem = p.cuda_memory_stats() if dev == "cuda" else {"peak_requested": 0, "peak": 0}
        print("step %6d  loss %.4f  lr %.2e  norm %.2f  %6.0f tok/s  MFU %.0f%%  %.2fB tok  mem %.1f/%.1f GB"
              % (state["step"], train, lr, float(norm), tps, 100 * mfu, state["tokens"] / 1e9,
                 mem["peak_requested"] / 2 ** 30, mem["peak"] / 2 ** 30), flush=True)
        log({"step": state["step"], "loss": train, "lr": lr, "tok_s": tps, "tokens": state["tokens"],
             "hours": state["hours"], "norm": float(norm), "mem_gb": mem["peak_requested"] / 2 ** 30})
        t_mark, tok_mark = time.time(), 0
    if state["step"] % args.eval_every == 0:
        v = evaluate()
        log({"step": state["step"], "val": v, "tokens": state["tokens"], "hours": state["hours"]})
        print("step %6d  val %.4f" % (state["step"], v), flush=True)
        t_mark, tok_mark = time.time(), 0
    done = (time.time() > deadline or (end_step is not None and state["step"] >= end_step)
            or (args.max_steps and state["step"] >= args.max_steps))
    if done or time.time() - last_save > args.save_minutes * 60:
        save()
        last_save = time.time()
        t_mark, tok_mark = time.time(), 0
    if done:
        break
print("session over: step %d, %.3fB tokens, %.2f h of training in total" % (state["step"], state["tokens"] / 1e9,
                                                                             state["hours"]), flush=True)
