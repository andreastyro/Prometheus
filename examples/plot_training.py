"""A dashboard of a pretraining run: loss curves, learning rate, speed, progress.

    python examples/plot_training.py --modal gpt1b       # fetch the log from the Modal volume, open the page
    python examples/plot_training.py runs/log.jsonl      # a local log

Reads the log.jsonl that examples/pretrain_gpt.py appends to (one record per
logged step, one per validation) and writes one self-contained HTML page --
no external scripts, works offline. Also draws the model with
prometheus.visualise when --arch is given.
"""
import argparse
import html
import json
import math
import os
import subprocess
import sys
import webbrowser

ap = argparse.ArgumentParser()
ap.add_argument("log", nargs="?", help="a log.jsonl (default: the one fetched with --modal)")
ap.add_argument("--modal", metavar="RUN", help="fetch <RUN>/log.jsonl from the prometheus-pretrain volume")
ap.add_argument("--out", default="build/training_dashboard.html")
ap.add_argument("--target", type=float, default=20e9, help="tokens for the full run (Chinchilla: 20 per parameter)")
ap.add_argument("--params", type=float, default=1.009e9)
ap.add_argument("--cost-per-hour", type=float, default=2.9)
ap.add_argument("--arch", action="store_true", help="also draw the model (embed 2048, 16 heads, 18 layers)")
ap.add_argument("--no-open", action="store_true")
args = ap.parse_args()

path = args.log
if args.modal:
    folder = os.path.join("build", "runs", args.modal)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "log.jsonl")
    subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "prometheus-pretrain",
                    args.modal + "/log.jsonl", path], check=True)
if not path or not os.path.exists(path):
    sys.exit("no log: pass a log.jsonl or --modal RUN")

# a session that resumed from an earlier checkpoint repeats steps: the last record wins
train, val = {}, {}
for line in open(path, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    (val if "val" in r else train)[r["step"]] = r
train = [train[k] for k in sorted(train)]
val = [val[k] for k in sorted(val)]
if not train and not val:
    sys.exit("the log is empty")


# ── charts: inline SVG ─────────────────────────────────────────────────────
W, H, PL, PR, PT, PB = 640, 260, 56, 16, 16, 40


def ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=mag * 10)
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-12:
        out.append(t)
        t += step
    return out


def fmt(v):
    a = abs(v)
    if a >= 1e9:
        return "%gB" % round(v / 1e9, 2)
    if a >= 1e6:
        return "%gM" % round(v / 1e6, 2)
    if a >= 1e3:
        return "%gk" % round(v / 1e3, 1)
    if a and a < 1e-2:
        return "%.0e" % v
    return "%g" % round(v, 3)


def chart(title, series, xlabel, ylabel, ylog=False):
    """series: [(name, [(x, y)], css class, 'line' | 'dots')]"""
    pts = [pt for _, s, _, _ in series for pt in s]
    if not pts:
        return ""
    xs = [x for x, _ in pts]
    ys = [y for _, y in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 == x0:
        x1 = x0 + 1
    pad = (y1 - y0) * 0.06 or abs(y0) * 0.1 or 1
    y0, y1 = y0 - pad, y1 + pad
    if not ylog:
        y0 = max(y0, 0) if min(ys) >= 0 and min(ys) < (y1 - y0) else y0
    sx = lambda x: PL + (x - x0) / (x1 - x0) * (W - PL - PR)            # noqa: E731
    sy = lambda y: PT + (1 - (y - y0) / (y1 - y0)) * (H - PT - PB)      # noqa: E731
    g = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s">' % (W, H, html.escape(title))]
    for t in ticks(y0, y1):
        g.append('<line class="grid" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % (PL, W - PR, sy(t), sy(t)))
        g.append('<text class="tick" x="%d" y="%.1f" text-anchor="end">%s</text>' % (PL - 6, sy(t) + 4, fmt(t)))
    for t in ticks(x0, x1, 6):
        g.append('<text class="tick" x="%.1f" y="%d" text-anchor="middle">%s</text>' % (sx(t), H - PB + 16, fmt(t)))
    g.append('<line class="axis" x1="%d" x2="%d" y1="%d" y2="%d"/>' % (PL, W - PR, H - PB, H - PB))
    g.append('<text class="label" x="%d" y="%d" text-anchor="middle">%s</text>' % ((PL + W - PR) // 2, H - 4, xlabel))
    g.append('<text class="label" x="12" y="%d" text-anchor="middle" transform="rotate(-90 12 %d)">%s</text>'
             % ((PT + H - PB) // 2, (PT + H - PB) // 2, ylabel))
    for name, s, cls, kind in series:
        if not s:
            continue
        if kind == "line":
            d = " ".join("%s%.1f,%.1f" % ("M" if i == 0 else "L", sx(x), sy(y)) for i, (x, y) in enumerate(s))
            g.append('<path class="%s" d="%s"><title>%s</title></path>' % (cls, d, html.escape(name)))
        else:
            for x, y in s:
                g.append('<circle class="%s" cx="%.1f" cy="%.1f" r="3.5"><title>%s: %s at %s</title></circle>'
                         % (cls, sx(x), sy(y), html.escape(name), fmt(y), fmt(x)))
    g.append("</svg>")
    legend = "".join('<span class="key %s">%s</span>' % (cls, html.escape(name)) for name, s, cls, _ in series if s)
    return '<section class="card"><h2>%s</h2><div class="legend">%s</div>%s</section>' % (
        html.escape(title), legend, "".join(g))


def smooth(pts, k=0.9):
    out, m = [], None
    for x, y in pts:
        m = y if m is None else k * m + (1 - k) * y
        out.append((x, m))
    return out


T = lambda r: r["tokens"]                                                 # noqa: E731
loss = [(T(r), r["loss"]) for r in train if "loss" in r]
vals = [(T(r), r["val"]) for r in val if "tokens" in r] or [(0, r["val"]) for r in val]
last = train[-1] if train else val[-1]
tokens = last.get("tokens", 0)
hours = max([r.get("hours", 0) for r in train + val] or [0])
best = min((v for _, v in vals), default=float("nan"))
speed = [r["tok_s"] for r in train[-20:] if "tok_s" in r]
tps = sorted(speed)[len(speed) // 2] if speed else 0
left_h = (args.target - tokens) / tps / 3600 if tps else float("nan")

tiles = [
    ("Step", "{:,}".format(last["step"])),
    ("Tokens seen", fmt(tokens)),
    ("Of the full run", "%.2f%%" % (100 * tokens / args.target)),
    ("Validation loss", "%.3f" % vals[-1][1] if vals else "—"),
    ("Best validation", "%.3f" % best if vals else "—"),
    ("Speed", "%s tok/s" % fmt(tps) if tps else "—"),
    ("GPU time", "%.1f h" % hours),
    ("Spent (est.)", "$%.0f" % (hours * args.cost_per_hour)),
    ("To the full run", "%.0f h, $%.0f" % (left_h, left_h * args.cost_per_hour) if tps else "—"),
]

charts = [
    chart("Loss", [("train", loss, "s1 thin", "line"), ("train, smoothed", smooth(loss), "s1", "line"),
                   ("validation", vals, "s2", "dots")], "tokens", "loss"),
    chart("Learning rate", [("lr", [(r["step"], r["lr"]) for r in train if "lr" in r], "s3", "line")],
          "step", "learning rate"),
    chart("Throughput", [("tokens / s", [(r["step"], r["tok_s"]) for r in train if "tok_s" in r], "s4", "line")],
          "step", "tokens / s"),
    chart("Gradient norm (before clipping)", [("norm", [(r["step"], r["norm"]) for r in train if "norm" in r],
                                               "s5", "line")], "step", "norm"),
]

arch = ""
if args.arch:
    try:
        import prometheus as p
        from prometheus.visualise import _collect, _make_svg
        m = p.GPT(50257, 1024, 2048, 16, 18, 0, True)
        arch = '<section class="card wide"><h2>Model</h2><div class="arch">%s</div></section>' % _make_svg(
            "GPT", _collect(m))
    except Exception as e:  # noqa: BLE001
        print("(no architecture diagram: %s)" % e)

page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pretraining Run</title>
<style>
:root { --bg:#f7f7f5; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --grid:#e6e6e3; --line:#c9c9c5;
        --s1:#2f6fda; --s2:#d9480f; --s3:#2b8a3e; --s4:#7048e8; --s5:#c2255c; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#111214; --card:#1a1b1e; --ink:#ececec; --muted:#9a9aa0; --grid:#2a2b2f; --line:#3a3b40;
  --s1:#6ea0ff; --s2:#ff8a4c; --s3:#5fd07a; --s4:#a48bff; --s5:#ff6b9a; } }
:root[data-theme="dark"] { --bg:#111214; --card:#1a1b1e; --ink:#ececec; --muted:#9a9aa0; --grid:#2a2b2f;
  --line:#3a3b40; --s1:#6ea0ff; --s2:#ff8a4c; --s3:#5fd07a; --s4:#a48bff; --s5:#ff6b9a; }
* { box-sizing:border-box }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif }
main { max-width:1360px; margin:0 auto; padding:28px 16px 48px }
h1 { font-size:22px; margin:0 0 4px } .sub { color:var(--muted); margin:0 0 22px }
.tiles { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px; margin-bottom:18px }
.tile { background:var(--card); border-radius:10px; padding:12px 14px }
.tile b { display:block; font-size:20px; font-variant-numeric:tabular-nums } .tile span { color:var(--muted); font-size:12px }
.grid2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%%,560px),1fr)); gap:14px }
.card { background:var(--card); border-radius:12px; padding:14px 16px; min-width:0 }
.card.wide { grid-column:1/-1 } .arch { overflow-x:auto } .arch svg { max-width:none }
h2 { font-size:14px; margin:0 0 4px; font-weight:600 }
.legend { display:flex; gap:14px; flex-wrap:wrap; font-size:12px; color:var(--muted); margin-bottom:4px }
.key::before { content:""; display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px;
               vertical-align:-1px; background:currentColor }
.key.s1 { color:var(--s1) } .key.s2 { color:var(--s2) } .key.s3 { color:var(--s3) } .key.s4 { color:var(--s4) }
.key.s5 { color:var(--s5) } .key.thin { opacity:.5 }
svg { width:100%%; height:auto; display:block }
.grid { stroke:var(--grid) } .axis { stroke:var(--line) }
.tick, .label { fill:var(--muted); font-size:11px; font-family:inherit }
path { fill:none; stroke-width:2; stroke-linejoin:round } path.thin { stroke-width:1; opacity:.35 }
path.s1 { stroke:var(--s1) } path.s3 { stroke:var(--s3) } path.s4 { stroke:var(--s4) } path.s5 { stroke:var(--s5) }
circle.s2 { fill:var(--s2) }
</style></head><body><main>
<h1>Prometheus GPT pretraining</h1>
<p class="sub">%s parameters on FineWeb &middot; %s &middot; target %s tokens</p>
<div class="tiles">%s</div>
<div class="grid2">%s%s</div>
</main></body></html>""" % (
    fmt(args.params), html.escape(os.path.basename(os.path.dirname(os.path.abspath(path))) or "run"),
    fmt(args.target),
    "".join('<div class="tile"><span>%s</span><b>%s</b></div>' % (html.escape(k), html.escape(v)) for k, v in tiles),
    "".join(charts), arch)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    f.write(page)
print("wrote %s (%d steps logged, %d validations)" % (args.out, len(train), len(val)))
if not args.no_open:
    webbrowser.open("file://" + os.path.abspath(args.out))
