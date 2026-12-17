"""Run a CPU analysis command on Modal and copy its output directory back (the laptop is not used for compute).

    DATA=resample_steer_confirm OUT=results/steering/length_explored \\
      modal run scripts/modal_cpu.py --cmd "python scripts/exp3_steering/length_hack.py --cells resample_steer_confirm --results results/steering/length_explored"

DATA: comma-separated repo paths mounted read-only next to the code (scripts/, src/, prompts/, configs/
are always there). OUT: the repo path the command writes; it is tarred and unpacked here. CPU and MEMORY (MB) size
the container (defaults 4 and 8192). TORCH=1 adds CPU torch for scripts that import it.
"""
from __future__ import annotations

import io
import os
import subprocess
import tarfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/repo"
DATA = [p for p in os.environ.get("DATA", "").split(",") if p]
OUT = os.environ.get("OUT", "")
CPU = float(os.environ.get("CPU", "4"))
MEMORY = int(os.environ.get("MEMORY", "8192"))

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "safetensors", "matplotlib", "pyyaml")
if os.environ.get("TORCH") == "1":
    image = image.pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
for d in ("scripts", "src", "prompts", "configs"):
    image = image.add_local_dir(ROOT / d, f"{REMOTE}/{d}", copy=True, ignore=["**/__pycache__", "**/*.svg"])
for d in DATA:
    p = ROOT / d
    image = image.add_local_dir(p, f"{REMOTE}/{d}") if p.is_dir() else image.add_local_file(p, f"{REMOTE}/{d}")

app = modal.App("jspace-cpu", image=image)


@app.function(cpu=CPU, memory=MEMORY, timeout=3 * 3600)
def run(cmd: str, out: str) -> bytes:
    env = {**os.environ, "PYTHONPATH": f"{REMOTE}/src", "PYTHONUNBUFFERED": "1"}
    print(f"$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, cwd=REMOTE, env=env)
    buf = io.BytesIO()
    if out and (Path(REMOTE) / out).exists():
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            t.add(Path(REMOTE) / out, arcname=out)
    if p.returncode:
        print(f"[modal_cpu] command failed with code {p.returncode}; returning whatever was written", flush=True)
    return buf.getvalue()


@app.local_entrypoint()
def main(cmd: str):
    data = run.remote(cmd, OUT)
    if data:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
            t.extractall(ROOT, filter="data")
        print(f"[modal_cpu] unpacked {OUT} into the repo")
    else:
        print("[modal_cpu] no output directory came back")
