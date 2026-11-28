"""A window to type prompts to a saved GPT and read its continuations.

    python examples/gpt_chat.py build/runs/a100/wikitext2/gpt_prometheus.safetensors

The model continues text; it is not instruction-tuned, so write the start of
a sentence ("The history of the city") rather than a question.
"""
import argparse
import threading
import tkinter as tk
from tkinter import scrolledtext

import numpy as np
import prometheus as p
import tiktoken

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--embed", type=int, default=256)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--seq", type=int, default=256)
ap.add_argument("--rope", action="store_true", help="the model uses RoPE (pretrain_gpt.py models do)")
args = ap.parse_args()

enc = tiktoken.get_encoding("gpt2")
model = p.GPT(enc.n_vocab, args.seq, args.embed, args.heads, args.layers, 0, args.rope)
saved = p.load_model(args.model)
params = model.parameters()
assert len(saved) == len(params), "the file has %d tensors, the model %d" % (len(saved), len(params))
for dst, src in zip(params, saved):
    dst.copy_from(src)
p.set_grad_enabled(False)
rng = np.random.default_rng()


def generate(prompt, n, temperature, emit):
    ids = enc.encode_ordinary(prompt) or [enc.encode_ordinary("\n")[0]]
    ids = ids[-(args.seq // 2):]                    # room left to generate
    cache = model.make_kv_cache()
    for t in ids[:-1]:
        model.forward_cached(int(t), cache)
    nxt = ids[-1]
    for _ in range(n):
        if cache.past_len >= args.seq - 1:
            break
        z = np.array(model.forward_cached(int(nxt), cache).data, dtype=np.float64) / temperature
        top = np.argpartition(z, -40)[-40:]
        w = np.exp(z[top] - z[top].max())
        nxt = int(top[rng.choice(len(top), p=w / w.sum())])
        emit(enc.decode([nxt]))


root = tk.Tk()
root.title("Prometheus GPT (%.0fM parameters)" % (sum(t.numel() for t in params) / 1e6))
root.geometry("820x600")
log = scrolledtext.ScrolledText(root, wrap=tk.WORD, font=("Segoe UI", 11), state=tk.DISABLED)
log.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))
log.tag_config("you", foreground="#1a5fb4", font=("Segoe UI", 11, "bold"))
log.tag_config("note", foreground="#777777", font=("Segoe UI", 9, "italic"))

bar = tk.Frame(root)
bar.pack(fill=tk.X, padx=8, pady=(0, 8))
entry = tk.Entry(bar, font=("Segoe UI", 11))
entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
temp = tk.Scale(bar, from_=0.2, to=1.5, resolution=0.1, orient=tk.HORIZONTAL, label="temperature", length=120)
temp.set(0.8)
temp.pack(side=tk.LEFT, padx=6)
length = tk.Scale(bar, from_=20, to=200, resolution=10, orient=tk.HORIZONTAL, label="tokens", length=120)
length.set(100)
length.pack(side=tk.LEFT)
button = tk.Button(bar, text="Continue")
button.pack(side=tk.LEFT, padx=(6, 0))


def write(text, tag=None):
    log.config(state=tk.NORMAL)
    log.insert(tk.END, text, tag)
    log.see(tk.END)
    log.config(state=tk.DISABLED)


def send(_=None):
    prompt = entry.get().strip()
    if not prompt or str(button["state"]) == "disabled":
        return
    entry.delete(0, tk.END)
    button.config(state=tk.DISABLED)
    write("\n\n" + prompt, "you")
    n, t = int(length.get()), float(temp.get())

    def work():
        generate(prompt, n, t, lambda s: root.after(0, write, s))
        root.after(0, lambda: button.config(state=tk.NORMAL))

    threading.Thread(target=work, daemon=True).start()


button.config(command=send)
entry.bind("<Return>", send)
write("A GPT trained from scratch with Prometheus. It continues text rather than answering: "
      "type the start of a sentence (\"The history of the city\", \"In 1998 the band\") and press Enter.", "note")
entry.focus()
root.mainloop()
