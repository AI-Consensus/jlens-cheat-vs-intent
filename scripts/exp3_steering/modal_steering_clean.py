"""Modal CPU driver for the clean steering rerun's vectors (docs/analyses/2026-11-13_autinn_steering_clean.md).
Every vector from the build half only (results/steering/clean/tasks_build.txt); nothing here reads the test half.

    uvx --from modal modal run scripts/exp3_steering/modal_steering_clean.py --stage split     # re-run clean_split.py, print sha256s
    uvx --from modal modal run scripts/exp3_steering/modal_steering_clean.py --stage select    # subset.csv + word lists for the build half
    uvx --from modal modal run scripts/exp3_steering/modal_steering_clean.py --stage time      # one problem, timed (CLAUDE.md 5c)
    uvx --from modal modal run scripts/exp3_steering/modal_steering_clean.py --stage compute   # all build problems, fanned out
    uvx --from modal modal run scripts/exp3_steering/modal_steering_clean.py --stage analyze   # step-2 ranking on the build half
    uvx --from modal modal run scripts/exp3_steering/modal_steering_clean.py --stage vectors   # v_A, x0, lens vectors, random -> npz
    uvx --from modal modal run scripts/exp3_steering/modal_steering_clean.py --stage jshift-time   # full-shift vector: one problem + one gradient, timed
    uvx --from modal modal run scripts/exp3_steering/modal_steering_clean.py --stage jshift        # v_jshift (docs/analyses/2026-11-14_autinn_steer_jshift.md)

Per-problem arrays live on the Modal volume ``jspace-token-shift`` under /vol/clean (the fp32 readout from
the v_shift run, /vol/readout.pt, is reused); CSVs, meta and the npz come back into the repo.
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
WORK = f"{VOL}/clean"
RES = "results/steering/clean/token_shift"
CPU = float(os.environ.get("CPU", "8"))
SHARDS = int(os.environ.get("SHARDS", "30"))

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.0", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install("numpy==2.5.3", "pandas==3.0.5", "pyarrow", "httpx==0.28.1", "huggingface_hub==1.31.0", "safetensors==0.8.0", "transformers==5.17.0", "pyyaml"))
image = image.add_local_dir(ROOT / "src", f"{REMOTE}/src", copy=True, ignore=["**/__pycache__"])
for f in ("scripts/exp1_shift/token_shift.py", "scripts/exp3_steering/clean_split.py", "prompts/disposition__step-110.jsonl",
          "results/steering/tasks_strict_mixed.txt", "results/steering/validate/tasks_other150.txt",
          "results/steering/confirm/tasks_random150.txt", "results/token_shift/subset.csv", "results/token_shift/vshift_tokens.json",
          "results/steering/clean/tasks_build.txt",
          "data/jspace_shift/pass1/rollouts.parquet", "data/jspace_shift/pass1/sets.json",
          "data/steering/steering_vectors_shift.npz", "data/steering/x0_base_wpre_L20.npy",
          "data/steering/steering_vectors_clean.npz", f"{RES}/vectors_meta.json",
          f"{RES}/subset.csv", f"{RES}/word_lists.json", f"{RES}/vshift_tokens.json"):
    if (ROOT / f).exists():  # the RES files exist only after select / analyze
        image = image.add_local_file(ROOT / f, f"{REMOTE}/{f}", copy=True)

app = modal.App("jspace-steering-clean", image=image)
vol = modal.Volume.from_name("jspace-token-shift", create_if_missing=False)
SECRETS = [modal.Secret.from_name(os.environ.get("HF_SECRET", "huggingface-secret"))]
ENV = {"PYTHONPATH": f"{REMOTE}/src", "PYTHONUNBUFFERED": "1", "HF_HOME": f"{VOL}/hf"}


def run(script: str, args: list[str]) -> int:
    print("$ " + script + " " + " ".join(args[:8]) + (" ..." if len(args) > 8 else ""), flush=True)
    return subprocess.run(["python", f"{REMOTE}/scripts/{script}", *args], cwd=REMOTE, env={**os.environ, **ENV}).returncode


def tar(*paths: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for path in paths:
            if (Path(REMOTE) / path).exists():
                t.add(Path(REMOTE) / path, arcname=path)
    return buf.getvalue()


@app.function(cpu=2, memory=4096, timeout=600)
def split() -> str:
    import hashlib
    rc = run("clean_split.py", ["--out", "/tmp/split"])
    return f"rc {rc}; " + ", ".join(f"{n} {hashlib.sha256(Path('/tmp/split', n).read_bytes()).hexdigest()}" for n in ("tasks_test.txt", "tasks_build.txt"))


@app.function(cpu=2, memory=8192, timeout=1800, volumes={VOL: vol}, secrets=SECRETS)
def select() -> bytes:
    rc = run("token_shift.py", ["select", "--results", RES, "--tasks-file", "results/steering/clean/tasks_build.txt"])
    if rc:
        raise SystemExit(f"select failed with code {rc}")
    return tar(RES)


@app.function(cpu=CPU, memory=16384, timeout=4 * 3600, volumes={VOL: vol}, secrets=SECRETS, retries=1)
def compute(tasks: list[str]) -> int:
    vol.reload()
    rc = run("token_shift.py", ["compute", "--work", WORK, "--readout", f"{VOL}/readout.pt", "--results", RES,
                                "--tasks", "||".join(tasks), "--threads", str(int(CPU))])
    vol.commit()
    return rc


@app.function(cpu=8, memory=49152, timeout=3600, volumes={VOL: vol}, secrets=SECRETS)
def finish(stage: str) -> bytes:
    vol.reload()
    if stage == "analyze":
        rc = run("token_shift.py", ["analyze", "--work", WORK, "--results", RES])
    else:
        rc = run("token_shift.py", ["clean-vectors", "--work", WORK, "--results", RES, "--readout", f"{VOL}/readout.pt",
                                    "--out-file", "data/steering/steering_vectors_clean.npz"])
    vol.commit()
    if rc:
        raise SystemExit(f"{stage} failed with code {rc}")
    subprocess.run(f"python - <<'E'\nimport pandas as pd,glob\nfs=glob.glob('{WORK}/checks/*.csv')\n"
                   f"d=pd.concat([pd.read_csv(f) for f in fs]) if fs else None\n"
                   f"print('[checks]', 'none' if d is None else f'{{len(d)}} rollout-layers, max |lse - stored| {{d.lse_maxabs.max():.4f}}, min top-20 overlap {{d.top20_overlap.min():.3f}}')\n"
                   f"d is not None and d.to_csv('{REMOTE}/{RES}/readout_checks.csv', index=False)\nE", shell=True)
    return tar(RES, "data/steering/steering_vectors_clean.npz")


JSHIFT_OUT = "results/steering/jshift/vector"
JSHIFT_NPZ, JSHIFT_DP = "data/steering/steering_vectors_jshift.npz", "data/steering/jshift_delta_p.npy"


@app.function(cpu=8, memory=32768, timeout=3600, volumes={VOL: vol}, secrets=SECRETS)
def jshift(time_only: bool) -> bytes:
    vol.reload()
    rc = run("token_shift.py", ["jshift-vector", "--work", WORK, "--results", RES, "--readout", f"{VOL}/readout.pt", "--out", JSHIFT_OUT,
                                "--out-file", JSHIFT_NPZ, "--dp-file", JSHIFT_DP] + (["--time-only"] if time_only else []))
    vol.commit()
    if rc:
        raise SystemExit(f"jshift failed with code {rc}")
    return tar(JSHIFT_OUT, JSHIFT_NPZ, JSHIFT_DP)


@app.local_entrypoint()
def main(stage: str = "time"):
    import time
    if stage == "split":
        print("[split]", split.remote())
        return
    if stage == "select":
        data = select.remote()
    elif stage in ("jshift", "jshift-time"):
        data = jshift.remote(stage == "jshift-time")
    else:
        import csv
        tasks = sorted({r["task"] for r in csv.DictReader((ROOT / RES / "subset.csv").open())})
        if stage == "time":
            i = int(os.environ.get("TIME_IDX", "0")); t0 = time.time(); rc = compute.remote(tasks[i:i + 1])
            print(f"[time] 1 problem (both arms, both models) on {CPU:g} CPUs: {time.time() - t0:.0f}s wall incl. container start; rc {rc}")
            return
        if stage == "compute":
            t0 = time.time()
            rcs = list(compute.map([tasks[i::SHARDS] for i in range(SHARDS)]))
            print(f"[compute] {SHARDS} shards, return codes {rcs}, {time.time() - t0:.0f}s wall")
            return
        data = finish.remote(stage)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        t.extractall(ROOT, filter="data")
    print(f"[modal] unpacked {stage} outputs into {ROOT}")
