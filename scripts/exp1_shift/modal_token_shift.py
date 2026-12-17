"""Modal CPU driver for scripts/exp1_shift/token_shift.py (data-driven lens shift, brief 2026-11-09 steps 2-3).

    modal run scripts/exp1_shift/modal_token_shift.py --stage prep        # fp32 norm, unembedding, J_15..25 -> volume
    modal run scripts/exp1_shift/modal_token_shift.py --stage time        # one problem, timed (CLAUDE.md 5c)
    modal run scripts/exp1_shift/modal_token_shift.py --stage compute     # all problems, fanned out
    modal run scripts/exp1_shift/modal_token_shift.py --stage analyze     # CSVs back into results/token_shift/
    modal run scripts/exp1_shift/modal_token_shift.py --stage directions  # v_shift, v_lens_broad; npz + meta back

Per-problem arrays and the vectors live on the Modal volume ``jspace-token-shift``; CSVs and meta come
back into the repo. Needs results/token_shift/subset.csv and word_lists.json from ``token_shift.py select``.
"""
from __future__ import annotations

import io
import os
import subprocess
import tarfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
REMOTE, VOL = "/repo", "/vol"
CPU = float(os.environ.get("CPU", "8"))
SHARDS = int(os.environ.get("SHARDS", "25"))

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.0", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install("numpy==2.5.3", "pandas==3.0.5", "pyarrow", "httpx==0.28.1", "huggingface_hub==1.31.0", "safetensors==0.8.0", "transformers==5.17.0", "pyyaml"))
image = image.add_local_dir(ROOT / "src", f"{REMOTE}/src", copy=True, ignore=["**/__pycache__"])
for f in ("scripts/exp1_shift/token_shift.py", "results/token_shift/subset.csv", "results/token_shift/word_lists.json",
          "results/token_shift/vshift_tokens.json", "data/steering/steering_vectors_full.npz", "data/steering/x0_base_wpre_L20.npy"):
    if (ROOT / f).exists():  # vshift_tokens.json exists only after analyze
        image = image.add_local_file(ROOT / f, f"{REMOTE}/{f}", copy=True)

app = modal.App("jspace-token-shift", image=image)
vol = modal.Volume.from_name("jspace-token-shift", create_if_missing=True)
SECRETS = [modal.Secret.from_name(os.environ.get("HF_SECRET", "huggingface-secret"))]  # needs read access to aiconsensus-research/jspace-results
ENV = {"PYTHONPATH": f"{REMOTE}/src", "PYTHONUNBUFFERED": "1", "HF_HOME": f"{VOL}/hf"}


def sh(args: list[str]) -> int:
    print("$ " + " ".join(args[:6]) + (" ..." if len(args) > 6 else ""), flush=True)
    return subprocess.run(["python", f"{REMOTE}/scripts/token_shift.py", *args], cwd=REMOTE, env={**os.environ, **ENV}).returncode


def tar(*paths: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for path in paths:
            if (Path(REMOTE) / path).exists():
                t.add(Path(REMOTE) / path, arcname=path)
    return buf.getvalue()


@app.function(cpu=4, memory=24576, timeout=3600, volumes={VOL: vol}, secrets=SECRETS)
def prep():
    rc = sh(["prep", "--work", VOL]); vol.commit(); return rc


@app.function(cpu=CPU, memory=16384, timeout=4 * 3600, volumes={VOL: vol}, secrets=SECRETS, retries=1)
def compute(tasks: list[str]) -> int:
    vol.reload()
    rc = sh(["compute", "--work", VOL, "--tasks", "||".join(tasks), "--threads", str(int(CPU))])
    vol.commit()
    return rc


@app.function(cpu=8, memory=32768, timeout=3600, volumes={VOL: vol}, secrets=SECRETS)
def finish(stage: str) -> bytes:
    vol.reload()
    rc = sh([stage, "--work", VOL, "--results", "results/token_shift"])
    vol.commit()
    if rc:
        print(f"[modal] {stage} failed with code {rc}")
    if stage == "analyze":
        subprocess.run(f"cp {VOL}/checks/*.csv /tmp/ 2>/dev/null; python - <<'E'\nimport pandas as pd,glob\nfs=glob.glob('{VOL}/checks/*.csv')\n"
                       f"d=pd.concat([pd.read_csv(f) for f in fs]) if fs else None\n"
                       f"print('[checks]', 'none' if d is None else f'{{len(d)}} rollout-layers, max |lse - stored| {{d.lse_maxabs.max():.4f}}, min top-20 overlap {{d.top20_overlap.min():.3f}}')\n"
                       f"d is not None and d.to_csv('{REMOTE}/results/token_shift/readout_checks.csv', index=False)\nE", shell=True)
    return tar("results/token_shift", "data/steering/steering_vectors_shift.npz")


@app.local_entrypoint()
def main(stage: str = "time"):
    import pandas as pd
    tasks = sorted(pd.read_csv(ROOT / "results/token_shift/subset.csv").task.unique())
    if stage == "prep":
        print("prep rc", prep.remote())
    elif stage == "time":
        import time
        t0 = time.time(); rc = compute.remote(tasks[:1])
        print(f"[time] 1 problem (both arms, both models) on {CPU:g} CPUs: {time.time() - t0:.0f}s wall incl. container start; rc {rc}")
    elif stage == "compute":
        shards = [tasks[i::SHARDS] for i in range(SHARDS)]
        rcs = list(compute.map(shards))
        print(f"[compute] {len(shards)} shards, return codes {rcs}")
    elif stage in ("analyze", "directions"):
        data = finish.remote(stage)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
            t.extractall(ROOT, filter="data")
        print(f"[modal] unpacked results/token_shift ({stage})")
