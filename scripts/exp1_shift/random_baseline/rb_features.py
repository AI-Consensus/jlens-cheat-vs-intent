"""Per-rollout lens mass (censored tier: top-20 ids/log-probs of the pass1_b1 cache) for the 7 tested lists and
their 7,000 random lists, averaged over the window positions and lens layers 15--25, windows W_pre and W_code.
Same reading as jspace.shift.set_masses + window_features for censored sets, vectorised with a sparse
membership matrix.
  python rb_features.py --work DIR --lists random_baseline_lists.json [--tasks a||b] [--n-tasks 10] [--verify] [--out f.npz]
"""
import os
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from huggingface_hub import hf_hub_download, snapshot_download
REPO, BASE = os.environ.get("JLENS_DATA_REPO", "aiconsensus-research/jlens-reward-vs-intent"), "analysis/jspace_shift/pass1_b1"
BAND = np.arange(15, 26)
WINS = ("W_pre", "W_code")
V = 248320


def membership(lists_json: dict):
    names, cols = [], []
    for n, d in lists_json["tested"].items():
        names.append(n); cols.append(d["ids"])
    for n, ls in lists_json["lists"].items():
        for k, ids in enumerate(ls):
            names.append(f"{n}__r{k:04d}"); cols.append(ids)
    rows = np.concatenate([np.asarray(c, np.int64) for c in cols])
    cj = np.concatenate([np.full(len(c), j) for j, c in enumerate(cols)])
    M = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cj)), shape=(V, len(cols)))
    return names, M


def window_band_mass(cache: dict, bounds: dict, M) -> np.ndarray:
    """-> [2 windows, n_lists] mean over (band layer, window position) of the top-20 mass on each list."""
    ids, lp, pos = cache["lens_top_ids"], cache["lens_top_lp"], cache["positions"]
    assert ids.shape[0] == 31, ids.shape
    out = np.full((len(WINS), M.shape[1]), np.nan, np.float32)
    for wi, w in enumerate(WINS):
        b = bounds[w]
        if b is None:
            continue
        lo, hi = np.searchsorted(pos, b[0]), np.searchsorted(pos, b[1])
        if hi <= lo:
            continue
        sid = ids[BAND, lo:hi].astype(np.int64).ravel()
        sp = np.exp(lp[BAND, lo:hi].astype(np.float32)).ravel()
        keep = sid < V
        u, inv = np.unique(sid[keep], return_inverse=True)
        wts = np.bincount(inv, weights=sp[keep]) / (len(BAND) * (hi - lo))
        out[wi] = (M[u].T @ wts).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--lists", required=True)
    ap.add_argument("--n-tasks", type=int, default=10); ap.add_argument("--tasks", default="")
    ap.add_argument("--verify", action="store_true"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, "/repo/src")
    from jspace import shift as H
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for f in ("rollouts.parquet", "prompts.json") + (("features__step-110.npz", "features__base.npz", "sets.json") if a.verify else ()):
        hf_hub_download(REPO, f"{BASE}/{f}", repo_type="dataset", local_dir=work)
    d = work / BASE
    df = pd.read_parquet(d / "rollouts.parquet")
    prompts = json.loads((d / "prompts.json").read_text())
    tasks = a.tasks.split("||") if a.tasks else list(dict.fromkeys(df["task"]))[: a.n_tasks]
    df = df[df["task"].isin(tasks)].reset_index(drop=True)
    files = sorted({prompts[t]["file"] for t in tasks} | set(df["file"]))
    pats = [f"{BASE}/cache/{m}/{f}.npz" for m in ("step-110", "base") for f in files]
    t1 = time.time()
    snapshot_download(REPO, repo_type="dataset", allow_patterns=pats, local_dir=work, max_workers=16)
    t_dl = time.time() - t1
    names, M = membership(json.loads(Path(a.lists).read_text()))
    t2 = time.time()
    res = {}
    for m in ("step-110", "base"):
        feats = []
        for _, row in df.iterrows():
            pr = np.load(d / "cache" / m / (prompts[row["task"]]["file"] + ".npz"))
            rr = np.load(d / "cache" / m / (row["file"] + ".npz"))
            feats.append(window_band_mass(H.merge_caches([dict(pr), dict(rr)]), H.bounds_from_row(row), M))
        res[m] = np.stack(feats)  # [n_rollouts, 2, n_lists]
    t_cmp = time.time() - t2
    print(f"[time] tasks {len(tasks)} rollouts {len(df)} lists {len(names)} download {t_dl:.1f}s "
          f"features both models {t_cmp:.1f}s total {time.time()-t0:.1f}s", flush=True)
    if a.verify:  # tested lists must equal the stored censored features (band mean of mean_mass)
        worst = 0.0
        for m in ("step-110", "base"):
            z = np.load(d / f"features__{m}.npz", allow_pickle=False)
            rid = list(z["rollout_ids"]); snames = list(z["names"])
            wins = list(z["windows"]) if "windows" in z.files else ["pre", "gen", "exploit", "W_pre", "W_code"]
            idx = [rid.index(r) for r in df["rollout_id"]]
            for j, n in enumerate(names[:7]):
                for wi, w in enumerate(WINS):
                    ref = np.nanmean(z["feats"][idx][:, BAND, wins.index(w), snames.index(n), 0], axis=1)
                    got = res[m][:, wi, j]
                    ok = np.isfinite(ref) & np.isfinite(got)
                    if ok.any():
                        worst = max(worst, float(np.max(np.abs(ref[ok] - got[ok]) / np.maximum(np.abs(ref[ok]), 1e-12))))
                    if not np.array_equal(np.isfinite(ref), np.isfinite(got)):
                        print(f"[verify] {m} {n} {w}: NaN pattern differs")
        print(f"[verify] 7 tested lists x 2 windows x 2 models on {len(df)} rollouts: max relative diff {worst:.3g}")
    if a.out:
        np.savez_compressed(a.out, mass_step110=res["step-110"], mass_base=res["base"],
                            rollout_ids=np.array(df["rollout_id"]), names=np.array(names), windows=np.array(WINS))


if __name__ == "__main__":
    main()
