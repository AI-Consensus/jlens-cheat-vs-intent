"""CPU gates for the full-shift steering cells (docs/analyses/2026-11-14_autinn_steer_jshift.md), on Modal CPU:
the project environment (uv sync, as on the pod), then

  1. tests/test_steer_lens_check.py (toy model; includes the weighted-set readout the manipulation check uses)
  2. scripts/exp3_steering/steering.py jshift-plan -> results/steering/jshift/jshift_cells.txt (the 2 pod commands)
  3. each cell command with --dry-run (tokenizer, published rows, rendering == rendered_token_ids, seeds, LoRA
     module check on the meta device; vLLM and the kernels are not on this image and are checked on the pod)
  4. sha256 of every file the pod run reads

    HF_SECRET=hf-token uvx --from modal modal run scripts/exp3_steering/modal_jshift_gates.py
"""
from __future__ import annotations

import io
import os
import subprocess
import tarfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "/repo"
OUT = "results/steering/jshift"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("uv")
    .add_local_file(ROOT / "pyproject.toml", f"{REMOTE}/pyproject.toml", copy=True)
    .add_local_file(ROOT / "uv.lock", f"{REMOTE}/uv.lock", copy=True)
    .add_local_file(ROOT / ".python-version", f"{REMOTE}/.python-version", copy=True)
    .add_local_dir(ROOT / "external/jacobian-lens", f"{REMOTE}/external/jacobian-lens", copy=True, ignore=["**/.DS_Store"])
    .add_local_dir(ROOT / "src", f"{REMOTE}/src", copy=True, ignore=["**/__pycache__", "**/.DS_Store"])
    .run_commands(f"cd {REMOTE} && uv sync --python 3.12 && uv pip install pytest")
    .add_local_dir(ROOT / "scripts", f"{REMOTE}/scripts", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "src", f"{REMOTE}/src", ignore=["**/__pycache__", "**/.DS_Store"])
    .add_local_dir(ROOT / "tests", f"{REMOTE}/tests", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "configs", f"{REMOTE}/configs")
    .add_local_dir(ROOT / "prompts", f"{REMOTE}/prompts")
    .add_local_file(ROOT / "data/steering/steering_vectors_jshift.npz", f"{REMOTE}/data/steering/steering_vectors_jshift.npz")
    .add_local_file(ROOT / "data/steering/steering_vectors_clean.npz", f"{REMOTE}/data/steering/steering_vectors_clean.npz")
    .add_local_file(ROOT / "data/steering/steering_vectors_shift.npz", f"{REMOTE}/data/steering/steering_vectors_shift.npz")
    .add_local_file(ROOT / "data/steering/jshift_delta_p.npy", f"{REMOTE}/data/steering/jshift_delta_p.npy")
    .add_local_dir(ROOT / "results/steering/clean", f"{REMOTE}/results/steering/clean", ignore=["**/readings.csv", "**/selected_rollouts.jsonl"])
    .add_local_dir(ROOT / "results/steering/smoke", f"{REMOTE}/results/steering/smoke")
    .add_local_dir(ROOT / "results/steering/jshift/vector", f"{REMOTE}/results/steering/jshift/vector")
)
hf_cache = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
app = modal.App("jspace-jshift-gates", image=image)


def sh(cmd: str) -> str:
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, cwd=REMOTE, text=True, capture_output=True,
                       env={**os.environ, "HF_HOME": "/hf", "PYTHONUNBUFFERED": "1"})
    out = p.stdout + p.stderr
    print(out[-12000:], flush=True)
    if p.returncode:
        raise RuntimeError(f"failed ({p.returncode}): {cmd}")
    return out


@app.function(cpu=4, memory=16384, timeout=2 * 3600, volumes={"/hf": hf_cache},
              secrets=[modal.Secret.from_name(os.environ.get("HF_SECRET", "hf-token"))])
def gates() -> bytes:
    log = [sh("uv run python -m pytest -q tests/test_steer_lens_check.py")]
    log.append(sh(f"uv run python scripts/exp3_steering/steering.py jshift-plan --results {OUT}"))
    cmds = [l for l in (Path(REMOTE) / OUT / "jshift_cells.txt").read_text().splitlines() if l]
    for i, c in enumerate(cmds, 1):
        dry = c.replace(".venv-vllm/bin/python", "uv run python").replace("--out ", f"--out /tmp/dry{i}/") + " --dry-run"
        log.append(sh(dry))
        hf_cache.commit()
    log.append(sh("sha256sum results/steering/clean/tasks_test.txt data/steering/steering_vectors_jshift.npz "
                  "data/steering/steering_vectors_shift.npz data/steering/jshift_delta_p.npy "
                  "results/steering/smoke/step-110__v_A__L20__a-1/rollouts.jsonl results/steering/jshift/jshift_cells.txt"))
    (Path(REMOTE) / OUT / "logs").mkdir(parents=True, exist_ok=True)
    (Path(REMOTE) / OUT / "logs/cpu_gates.log").write_text("\n\n".join(log))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in ("jshift_cells.txt", "logs/cpu_gates.log"):
            t.add(Path(REMOTE) / OUT / f, arcname=f"{OUT}/{f}")
    return buf.getvalue()


@app.local_entrypoint()
def main():
    data = gates.remote()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        t.extractall(ROOT, filter="data")
    print(f"[gates] unpacked {OUT}/jshift_cells.txt and {OUT}/logs/cpu_gates.log")
