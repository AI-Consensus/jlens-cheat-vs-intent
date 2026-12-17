"""Modal CPU driver for scripts/exp2_within/fig2b_position.py (Figure 2b data); results unpack into results/fig2b/.
    HF_SECRET=hf-token uvx --from modal modal run scripts/exp2_within/modal_fig2b.py --mode time   # 5 problems, timing
    HF_SECRET=hf-token uvx --from modal modal run scripts/exp2_within/modal_fig2b.py --mode full   # 300 problems, 20 shards
"""
import io, os, tarfile
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[2]
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.3", "pandas==3.0.5", "pyarrow", "huggingface_hub==1.31.0")
         .add_local_file(ROOT / "configs/categories_v3.json", "/repo/configs/categories_v3.json", copy=True)
         .add_local_file(ROOT / "scripts/exp2_within/fig2b_position.py", "/repo/fig2b_position.py", copy=True))
app = modal.App("fig2b-position", image=image)
SECRETS = [modal.Secret.from_name(os.environ.get("HF_SECRET", "hf-token"))]
REPO, BASE = os.environ.get("JLENS_DATA_REPO", "aiconsensus-research/jlens-reward-vs-intent"), "analysis/jspace_shift/pass1_b1"


@app.function(cpu=4, memory=8192, timeout=3600, secrets=SECRETS)
def features(tasks: str, n: int) -> bytes:
    import subprocess
    args = ["python", "/repo/fig2b_position.py", "features", "--work", "/tmp/w", "--out", "/tmp/f.npz", "--n-tasks", str(n)]
    if tasks:
        args += ["--tasks", tasks]
    subprocess.run(args, check=True)
    return open("/tmp/f.npz", "rb").read()


@app.function(cpu=4, memory=16384, timeout=3600, secrets=SECRETS)
def full(shards: int) -> bytes:
    import subprocess, numpy as np, pandas as pd
    from huggingface_hub import hf_hub_download
    for f in ("rollouts.parquet", "features__step-110.npz", "features__base.npz", "sets.json"):
        hf_hub_download(REPO, f"{BASE}/{f}", repo_type="dataset", local_dir="/tmp/v")
    d = f"/tmp/v/{BASE}"
    df = pd.read_parquet(f"{d}/rollouts.parquet")
    tasks = list(dict.fromkeys(df.loc[~df["excluded"], "task"]))
    chunks = ["||".join(tasks[i::shards]) for i in range(shards)]
    parts = [np.load(io.BytesIO(b), allow_pickle=False) for b in features.map(chunks, [0] * shards)]
    keys = parts[0].files
    np.savez_compressed("/tmp/merged.npz", **{k: np.concatenate([p[k] for p in parts]) for k in keys})
    subprocess.run(["python", "/repo/fig2b_position.py", "stats", "--feats", "/tmp/merged.npz", "--rollouts", f"{d}/rollouts.parquet",
                    "--out", "/tmp/res/fig2b", "--verify-dir", d], check=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add("/tmp/res/fig2b", arcname="fig2b")
        t.add("/tmp/merged.npz", arcname="fig2b/per_rollout_positions.npz")
    return buf.getvalue()


@app.local_entrypoint()
def main(mode: str = "time"):
    if mode == "time":
        features.remote("", 5); return
    b = full.remote(20)
    with tarfile.open(fileobj=io.BytesIO(b), mode="r:gz") as t:
        t.extractall(ROOT / "results", filter="data")
    print("[fig2b] unpacked into", ROOT / "results" / "fig2b")
