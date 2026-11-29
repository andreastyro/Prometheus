"""Pretraining sessions on Modal: examples/pretrain_gpt.py on an A100 80 GB,
checkpoints and data on a volume, so each session continues the last.

    modal run --detach tests/modal_pretrain.py --hours 7          # a session; returns at once, runs on Modal
    modal run --detach tests/modal_pretrain.py --hours 1 --extra "--decay 2000"
    modal app logs prometheus-pretrain                            # watch it
    modal volume get prometheus-pretrain gpt1b/checkpoint/model.safetensors .

The session stops itself at --hours (and Modal at --hours + 30 min at the
latest), so the cost is bounded: about $2.9 an hour (GPU, 4 cores, 32 GB).
"""
import os

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "make")
    .pip_install("numpy", "pybind11", "setuptools", "wheel", "torch", "tiktoken")
    .add_local_dir(
        ROOT, "/root/prometheus",
        ignore=["build", "build/**", ".git", ".git/**", "Testing", "Testing/**", "**/__pycache__", "data", "data/**",
                "**/*.pyd", "**/*.so", "**/*.egg-info", "*.egg-info/**", "PLAN.md", "CUDA_PLAN.md",
                "ROADMAP.md", ".vscode", ".vscode/**"],
    )
)
app = modal.App("prometheus-pretrain", image=image)
vol = modal.Volume.from_name("prometheus-pretrain", create_if_missing=True)


@app.function(gpu="A100-80GB", cpu=4, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def session(hours: float, extra: str, name: str):
    import subprocess
    import sys
    import threading
    import time

    os.chdir("/root/prometheus")
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", ".", "--no-build-isolation", "-q"],
                   check=True, env=dict(os.environ, PROMETHEUS_USE_OPENMP="1"))
    print("built in %.0f s" % (time.time() - t0), flush=True)

    stop = threading.Event()

    def commit():                     # checkpoints reach the volume while the session runs
        while not stop.wait(300):
            try:
                vol.commit()
            except Exception as e:     # noqa: BLE001
                print("volume commit:", e, flush=True)

    threading.Thread(target=commit, daemon=True).start()
    left = hours - (time.time() - t0) / 3600
    cmd = [sys.executable, "-u", "examples/pretrain_gpt.py", "--out", "/vol/" + name, "--data", "/vol/shards",
           "--hours", "%.3f" % left] + extra.split()
    print(" ".join(cmd), flush=True)
    # NVRTC / cuBLAS from the pip packages torch brought, on the loader path (as tests/modal_gpu.py)
    import glob
    site = subprocess.check_output([sys.executable, "-c", "import site; print(site.getsitepackages()[0])"],
                                   text=True).strip()
    libs = sorted(set(glob.glob(os.path.join(site, "nvidia", "*", "lib")) +
                      glob.glob(os.path.join(site, "nvidia", "*", "*", "lib"))))
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")]))
    code = subprocess.run(cmd, env=env).returncode
    stop.set()
    vol.commit()
    print("exit %d" % code, flush=True)


@app.local_entrypoint()
def main(hours: float = 1.0, extra: str = "", name: str = "gpt1b"):
    assert 0 < hours <= 23.5
    # handed to Modal and left: with `modal run --detach` the spawned call keeps
    # running after this exits, so nothing on this machine can cancel it (a
    # client killed while waiting on .remote() sent a cancel and stopped a session)
    call = session.with_options(timeout=int((hours + 0.5) * 3600)).spawn(hours, extra, name)
    print("started %s for %.2f h; watch: modal app logs prometheus-pretrain" % (call.object_id, hours))
