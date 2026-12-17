"""Modal CPU driver for the random-baseline controls.
  modal run modal_rb.py --mode build          # build 7x1000 lists (+ #5 readout), writes random_baseline_lists.json here
  modal run modal_rb.py --mode time           # 10-problem slice, verify against stored features, timing
  modal run modal_rb.py --mode full           # phase 2 (only after the frozen entry is committed)
"""
import os
from pathlib import Path
import modal
ROOT = Path(__file__).resolve().parents[3]; HERE = Path(__file__).resolve().parent
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.0", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install("numpy==2.5.3", "pandas==3.0.5", "pyarrow", "scipy", "huggingface_hub==1.31.0", "transformers==5.17.0", "tokenizers==0.23.2", "jinja2")
         .add_local_dir(ROOT / "src", "/repo/src", copy=True, ignore=["**/__pycache__"])
         .add_local_file(ROOT / "configs/categories_v3.json", "/repo/configs/categories_v3.json", copy=True)
         .add_local_file(ROOT / "prompts/disposition__step-110.jsonl", "/repo/prompts/disposition__step-110.jsonl", copy=True)
         .add_local_file(ROOT / "results/jspace_shift/pass1_b1/relative_shift.csv", "/repo/relative_shift.csv", copy=True)
         .add_local_file(HERE / "build_random_lists.py", "/repo/build_random_lists.py", copy=True)
         .add_local_file(HERE / "rb_features.py", "/repo/rb_features.py", copy=True)
         .add_local_file(HERE / "rb_stats.py", "/repo/rb_stats.py", copy=True))
app = modal.App("random-baseline-controls", image=image)
SECRETS = [modal.Secret.from_name("hf-token")]
VOL = modal.Volume.from_name("rb-inputs", create_if_missing=True)


@app.function(cpu=4, memory=16384, timeout=3600, secrets=SECRETS, volumes={"/vol": VOL})
def build() -> bytes:
    import subprocess
    subprocess.run(["python", "/repo/build_random_lists.py", "--repo", "/repo", "--rollouts", "/vol/rollouts_step110_explore.jsonl",
                    "--prompts", "/repo/prompts/disposition__step-110.jsonl", "--out", "/tmp/rb.json",
                    "--relshift", "/repo/relative_shift.csv"], check=True, env={**os.environ, "PYTHONPATH": "/repo/src"})
    return open("/tmp/rb.json", "rb").read()


@app.function(cpu=4, memory=16384, timeout=3600, secrets=SECRETS)
def features(lists: bytes, tasks: str, n: int, verify: bool, out: bool) -> bytes:
    import subprocess
    Path("/tmp/rb.json").write_bytes(lists)
    args = ["python", "/repo/rb_features.py", "--work", "/tmp/w", "--lists", "/tmp/rb.json", "--n-tasks", str(n)]
    if tasks: args += ["--tasks", tasks]
    if verify: args += ["--verify"]
    if out: args += ["--out", "/tmp/f.npz"]
    subprocess.run(args, check=True, env={**os.environ, "PYTHONPATH": "/repo/src"})
    return open("/tmp/f.npz", "rb").read() if out else b""


@app.function(cpu=4, memory=16384, timeout=3600, secrets=SECRETS, volumes={"/vol": VOL})
def full(lists: bytes, shards: int) -> bytes:
    """Phase 2, all on Modal: sharded features for all 300 problems, merge, rb_stats; returns a tar of the results."""
    import io, subprocess, tarfile, numpy as np, pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(os.environ.get("JLENS_DATA_REPO", "aiconsensus-research/jlens-reward-vs-intent"), "analysis/jspace_shift/pass1_b1/rollouts.parquet", repo_type="dataset")
    tasks = list(dict.fromkeys(pd.read_parquet(p)["task"]))
    chunks = ["||".join(tasks[i::shards]) for i in range(shards)]
    parts = [np.load(io.BytesIO(b), allow_pickle=True) for b in features.map([lists] * shards, chunks, [0] * shards, [False] * shards, [True] * shards)]
    np.savez_compressed("/tmp/merged.npz", mass_step110=np.concatenate([z["mass_step110"] for z in parts]),
                        mass_base=np.concatenate([z["mass_base"] for z in parts]),
                        rollout_ids=np.concatenate([z["rollout_ids"] for z in parts]).astype(str), names=parts[0]["names"].astype(str), windows=parts[0]["windows"].astype(str))
    Path("/tmp/rb.json").write_bytes(lists)
    subprocess.run(["python", "/repo/rb_stats.py", "--feats", "/tmp/merged.npz", "--rollouts", p, "--lists", "/tmp/rb.json", "--out", "/tmp/res"], check=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add("/tmp/res", arcname="random_baseline")
    Path("/vol/random_baseline_results.tar.gz").write_bytes(buf.getvalue())  # survives a dropped client
    VOL.commit()
    return buf.getvalue()


@app.local_entrypoint()
def main(mode: str = "build"):
    if mode == "upload":
        with VOL.batch_upload(force=True) as b:
            b.put_file(str(ROOT / "data/resample_vllm/step-110/rollouts.jsonl"), "/rollouts_step110_explore.jsonl")
        print("[upload] done"); return
    if mode == "build":
        b = build.remote()
        (HERE / "random_baseline_lists.json").write_bytes(b)
        print(f"[build] {len(b)} bytes -> {HERE / 'random_baseline_lists.json'}"); return
    lists = (ROOT / "configs/random_baseline_lists.json").read_bytes()
    if mode == "time":
        features.remote(lists, "", 10, True, False); return
    if mode == "full":
        b = full.remote(lists, 30)
        (HERE / "random_baseline_results.tar.gz").write_bytes(b)
        print(f"[full] {len(b)} bytes -> {HERE / 'random_baseline_results.tar.gz'}; unpack into results/jspace_shift/")
