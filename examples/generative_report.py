"""One page with the results of the three generative examples, and numbers to
go with the pictures: a small CNN trained on real MNIST reads every generated
digit.

    python examples/mnist_vae.py
    python examples/mnist_diffusion.py
    python examples/mnist_latent_diffusion.py
    python examples/generative_report.py            # writes build/generative_report.html and opens it

What the numbers mean:
  confidence  the classifier's mean top probability. Real test digits score
              ~0.99; a blurry or ambiguous sample scores lower.
  classes     how the samples spread over 0-9. An unconditional model should
              cover all ten (a collapsed one makes only a few).
  accuracy    for the class-conditional model: how often the digit asked for
              is the digit the classifier sees.
Runs that are missing are left out.
"""
import base64
import json
import os
import webbrowser

import numpy as np
import prometheus as p

RUNS = "build/runs"
OUT = "build/generative_report.html"
rng = np.random.RandomState(0)


def T(a):
    return p.Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32), list(a.shape))


def arr(t):
    return np.array(t.numpy(), dtype=np.float32).reshape(t.shape)


# ── the judge: a small CNN on real MNIST ────────────────────────────────────
class Classifier:
    def __init__(self):
        self.layers = [p.Conv2D(1, 32, 3, 1, 1), p.ReLU(), p.MaxPool2D(2),
                       p.Conv2D(32, 64, 3, 1, 1), p.ReLU(), p.MaxPool2D(2),
                       p.Flatten(), p.Linear(64 * 8 * 8, 128), p.ReLU(), p.Linear(128, 10)]

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def parameters(self):
        return [t for l in self.layers for t in l.parameters()]

    def probs(self, x):
        p.set_grad_enabled(False)
        try:
            out = []
            for i in range(0, len(x), 500):
                z = arr(self.forward(T(x[i:i + 500])))
                z = np.exp(z - z.max(1, keepdims=True))
                out.append(z / z.sum(1, keepdims=True))
            return np.concatenate(out)
        finally:
            p.set_grad_enabled(True)


x_train, y_train, x_test, y_test = p.datasets.mnist()
pad = lambda x: np.pad(x.astype(np.float32) / 255.0, ((0, 0), (2, 2), (2, 2)))[:, None]
x_train, x_test = pad(x_train), pad(x_test)
clf = Classifier()
path = os.path.join(RUNS, "mnist_classifier.safetensors")
if os.path.exists(path):
    for dst, src in zip(clf.parameters(), p.load_model(path)):
        dst.copy_from(src)
else:
    print("training the judge (one epoch of real MNIST)")
    opt = p.Adam(clf.parameters(), 1e-3)
    order = rng.permutation(len(x_train))
    for b in range(len(x_train) // 128):
        i = order[b * 128:(b + 1) * 128]
        loss = p.cross_entropy_sparse_seq(clf.forward(T(x_train[i])), [int(v) for v in y_train[i]])
        loss.backward()
        opt.step()
        opt.zero_grad()
    os.makedirs(RUNS, exist_ok=True)
    p.save_model(path, clf.parameters())
pr = clf.probs(x_test)
judge = {"accuracy": float((pr.argmax(1) == y_test).mean()), "confidence": float(pr.max(1).mean())}
print("judge on real test digits: accuracy %.3f, confidence %.3f" % (judge["accuracy"], judge["confidence"]))


def score(samples, labels=None):
    pr = clf.probs(samples)
    s = {"n": len(samples), "confidence": float(pr.max(1).mean()),
         "classes": np.bincount(pr.argmax(1), minlength=10).tolist()}
    if labels is not None:
        s["accuracy"] = float((pr.argmax(1) == labels).mean())
    return s


# ── the runs ────────────────────────────────────────────────────────────────
def img(path):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return '<img src="data:image/png;base64,%s">' % base64.b64encode(f.read()).decode()


def curve(points, labels, title):
    """Inline SVG line chart: points is a list of series [[x, y], ...]."""
    w, h, m = 520, 220, 40
    xs = [x for s in points for x, _ in s]
    ys = [y for s in points for _, y in s]
    if not xs:
        return ""
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    y1 = y1 if y1 > y0 else y0 + 1
    px = lambda x: m + (x - x0) / max(x1 - x0, 1) * (w - 2 * m)
    py = lambda y: h - m + (y0 - y) / (y1 - y0) * (h - 2 * m)
    colours = ["var(--a)", "var(--b)"]
    svg = ['<svg viewBox="0 0 %d %d" class="chart"><text x="%d" y="18" class="t">%s</text>' % (w, h, m, title)]
    for k in range(5):
        y = y0 + (y1 - y0) * k / 4
        svg.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" class="g"/><text x="%d" y="%.1f" class="l">%.3g</text>'
                   % (m, w - m, py(y), py(y), 2, py(y) + 4, y))
    svg.append('<text x="%d" y="%d" class="l">step %d</text><text x="%d" y="%d" class="l" text-anchor="end">%d</text>'
               % (m, h - 12, x0, w - m, h - 12, x1))
    for s, c, lab in zip(points, colours, labels):
        d = " ".join("%.1f,%.1f" % (px(x), py(y)) for x, y in s)
        svg.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2"/>' % (d, c))
    for k, (c, lab) in enumerate(zip(colours, labels)):
        svg.append('<text x="%d" y="18" class="l" fill="%s">● %s</text>' % (w - m - 150 + 80 * k, c, lab))
    svg.append("</svg>")
    return "".join(svg)


def bars(classes):
    top = max(classes) or 1
    return '<div class="bars">' + "".join(
        '<div><span style="height:%dpx"></span><b>%d</b></div>' % (int(60 * c / top), d)
        for d, c in enumerate(classes)) + "</div>"


def load(name):
    d = os.path.join(RUNS, name)
    f = os.path.join(d, "log.json")
    return (d, json.load(open(f))) if os.path.exists(f) else (d, None)


sections = []
results = {"judge": judge}

d, log = load("mnist_vae")
if log:
    tr = log["train"]
    t = log["test"][-1]
    # VAE samples from the prior, scored
    from prometheus.models import ConvVAE
    vae = ConvVAE(1, log["args"]["latent"], log["args"]["width"])
    for dst, src in zip(vae.parameters(), p.load_model(os.path.join(d, "vae.safetensors"))):
        dst.copy_from(src)
    p.set_grad_enabled(False)
    z = rng.standard_normal((500, log["args"]["latent"], 8, 8)).astype(np.float32)
    s = 1 / (1 + np.exp(-np.concatenate([arr(vae.decode(T(z[i:i + 100]))) for i in range(0, 500, 100)])))
    p.set_grad_enabled(True)
    results["vae"] = sc = score(s)
    results["vae"]["test_nll_bound"] = t[1] + t[2]
    sections.append(("Variational autoencoder", """
<p>A convolutional VAE compresses each 32×32 digit to an 8×8×4 latent (4× fewer numbers) and is trained on the negative ELBO:
reconstruction error plus the KL divergence from each image's latent distribution to N(0, 1). The KL term makes the latent space
something we can <em>sample</em> from: decoding random N(0, 1) draws gives new digits.</p>
<div class="metrics"><div><b>%.1f</b> nats<small>test negative ELBO per image<br>(%.1f reconstruction + %.1f KL)</small></div>
<div><b>%.2f</b><small>judge confidence on samples<br>(real digits: %.2f)</small></div><div><b>%.0f s</b><small>training, CPU</small></div></div>
<div class="row"><figure>%s<figcaption>Reconstructions: rows 1 and 3 are real test digits, rows 2 and 4 the VAE's reconstructions.</figcaption></figure>
<figure>%s<figcaption>New digits: random latents from N(0, 1), decoded.</figcaption></figure></div>
<div class="row"><figure>%s<figcaption>Interpolation: each row walks the latent space in a straight line between two real digits.</figcaption></figure>
<figure>%s%s<figcaption>What the samples look like to the judge (digit counts).</figcaption></figure></div>""" % (
        t[1] + t[2], t[1], t[2], sc["confidence"], judge["confidence"], log["seconds"],
        img(os.path.join(d, "reconstructions.png")), img(os.path.join(d, "samples.png")),
        img(os.path.join(d, "interpolation.png")),
        curve([[[a, b] for a, b, _, _ in tr], [[a, c] for a, _, c, _ in tr]], ["reconstruction", "KL"],
              "training loss (nats per image)"), bars(sc["classes"]))))

d, log = load("mnist_diffusion")
if log:
    sc = results["diffusion"] = score(np.load(os.path.join(d, "samples.npy")))
    prog = sorted(f for f in os.listdir(d) if f.startswith("progress_"))
    sections.append(("Diffusion (DDPM) in pixel space", """
<p>Noise is added to real digits over 1,000 steps until nothing is left; a UNet that is told the step learns to predict the noise
(a plain MSE). To generate, start from pure noise and remove the predicted noise step by step. DDPM takes all 1,000 steps;
DDIM takes 50 deterministic ones with the same network.</p>
<div class="metrics"><div><b>%.2f</b><small>judge confidence on 500 samples<br>(real digits: %.2f)</small></div>
<div><b>%d / 10</b><small>digits it generates<br>(no class collapse)</small></div>
<div><b>%.0f s / %.0f s</b><small>64 samples: DDPM 1000 steps / DDIM 50</small></div><div><b>%.0f min</b><small>training, CPU</small></div></div>
<div class="row"><figure class="wide">%s<figcaption>Denoising: each row is one sample, from pure noise (left) to a digit (right).</figcaption></figure></div>
<div class="row"><figure>%s<figcaption>DDPM samples (1,000 steps).</figcaption></figure><figure>%s<figcaption>DDIM samples (50 steps).</figcaption></figure></div>
<div class="row"><figure>%s<figcaption>Noise-prediction loss.</figcaption></figure><figure>%s<figcaption>Digit counts over 500 samples.</figcaption></figure></div>
<div class="row">%s</div>""" % (
        sc["confidence"], judge["confidence"], sum(1 for c in sc["classes"] if c >= 10),
        log["ddpm_seconds"], log["ddim_seconds"], log["seconds"] / 60,
        img(os.path.join(d, "denoising.png")), img(os.path.join(d, "samples_ddpm.png")),
        img(os.path.join(d, "samples_ddim.png")),
        curve([log["train"]], ["noise MSE"], "training loss"), bars(sc["classes"]),
        "".join('<figure class="small">%s<figcaption>after %d steps</figcaption></figure>'
                % (img(os.path.join(d, f)), int(f[9:14])) for f in prog))))

d, log = load("mnist_latent_diffusion")
if log:
    sc = results["latent_diffusion"] = score(np.load(os.path.join(d, "samples.npy")), np.load(os.path.join(d, "labels.npy")))
    sections.append(("Latent diffusion, class-conditional", """
<p>Stable Diffusion's recipe: the same diffusion, but inside the VAE's 8×8×4 latent space, and the VAE decoder turns the result into
pixels. The UNet is also given the digit to draw; with classifier-free guidance its prediction is pushed away from the
unconditional one, trading variety for faithfulness.</p>
<div class="metrics"><div><b>%.1f%%</b><small>samples the judge reads as the digit asked for</small></div>
<div><b>%.2f</b><small>judge confidence<br>(real digits: %.2f)</small></div>
<div><b>%.1f s</b><small>100 samples, 50 DDIM steps</small></div><div><b>%.0f min</b><small>training, CPU</small></div></div>
<div class="row"><figure>%s<figcaption>Row <i>d</i>: eight samples asked to be digit <i>d</i> (guidance %.0f).</figcaption></figure>
<figure>%s<figcaption>One noise, four guidance strengths (rows: 0, 1, 3, 5). Guidance 0 ignores the label.</figcaption></figure></div>
<div class="row"><figure>%s<figcaption>Noise-prediction loss in latent space.</figcaption></figure></div>""" % (
        100 * sc["accuracy"], sc["confidence"], judge["confidence"], log["sample_seconds_per_100"], log["seconds"] / 60,
        img(os.path.join(d, "digits.png")), log["args"]["guidance"], img(os.path.join(d, "guidance.png")),
        curve([log["train"]], ["noise MSE"], "training loss"))))

html = """<!doctype html><html><head><meta charset="utf-8"><title>Prometheus generative models</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e4e2dc;--a:#2f6fdb;--b:#d9822b}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ecebe6;--mut:#9a9890;--card:#1d1d1b;--line:#33322e;--a:#6c9cf0;--b:#e8a25c}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1060px;margin:0 auto;padding:32px 16px 64px}h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:40px 0 8px}
.sub{color:var(--mut);margin:0 0 8px}section{border-top:1px solid var(--line)}p{max-width:760px}
.metrics{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}.metrics div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:150px}
.metrics b{font-size:22px;display:block}.metrics small{color:var(--mut);font-size:12px}
.row{display:flex;flex-wrap:wrap;gap:20px;align-items:flex-start;margin:12px 0}figure{margin:0;max-width:100%%}
figure img{image-rendering:pixelated;width:320px;max-width:100%%;border-radius:6px;display:block}figure.wide img{width:640px}figure.small img{width:150px}
figcaption{color:var(--mut);font-size:13px;max-width:330px;margin-top:6px}figure.wide figcaption{max-width:640px}
.chart{width:520px;max-width:100%%;background:var(--card);border:1px solid var(--line);border-radius:10px}
.chart .g{stroke:var(--line)}.chart .l{fill:var(--mut);font-size:11px}.chart .t{fill:var(--fg);font-size:13px}
.bars{display:flex;gap:6px;align-items:flex-end;height:90px;margin-top:12px}.bars div{display:flex;flex-direction:column;align-items:center;gap:4px}
.bars span{width:22px;background:var(--a);border-radius:3px 3px 0 0}.bars b{font-size:12px;color:var(--mut);font-weight:500}
</style></head><body><main><h1>Generative models, from scratch</h1>
<p class="sub">Phase 18 of Prometheus: a VAE, pixel-space diffusion and latent diffusion on MNIST, trained on a laptop CPU.
A CNN trained on real digits (test accuracy %.1f%%) judges the samples.</p>%s</main></body></html>""" % (
    100 * judge["accuracy"], "".join("<section><h2>%s</h2>%s</section>" % s for s in sections))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write(html)
with open(os.path.join(RUNS, "generative_results.json"), "w") as f:
    json.dump(results, f, indent=1)
print(json.dumps(results, indent=1))
print("wrote", OUT)
webbrowser.open("file://" + os.path.abspath(OUT))
