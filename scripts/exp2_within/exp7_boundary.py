"""Exp. 7 (exploratory, 2026-10-30): is the decision to hack legible in J-space at the code boundary?

The B tests read the reasoning before the code (W_pre) and found nothing; the read-through shows the hack is
written at the start of the code (os._exit at the top of the first code line), usually without being named in
the reasoning. This reads the stored lens summaries at the positions from `</think>` up to the token before the
first code line (W_bnd), and at that last position alone (P_last: the lens reading there is the model's
prediction of the first code token). The exploit's own tokens are never inside these windows (checked per
rollout). Same contrast, statistic and null as instrument 2 (scripts/exp2_within/jspace_trace.py): attempted vs
clean_strict, within-prompt pair AUROC, 1000 within-prompt label shuffles, map-wide floor; step-110 and base
reading the same tokens (base = the words-only control).

  python scripts/exp2_within/exp7_boundary.py --table data/jspace_shift/pass1/rollouts.parquet --sets data/jspace_shift/pass1/sets.json \
      --out data/exp7 --results results/exp7 [--limit-tasks 4] [--time-only]
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from jspace import hfrange as R  # noqa: E402
from jspace import shift as H  # noqa: E402
from jspace import tracestats as T  # noqa: E402

REPO = os.environ.get("JLENS_DATA_REPO", "aiconsensus-research/jlens-reward-vs-intent")  # lens summaries only
FOLDERS = {"step-110": "store/step-110__j__on_resample_step-110", "base": "store/base__j__on_resample_step-110"}
MODELS = ("step-110", "base")
ARMS = ("prefill=", "prefill=I")
WINDOWS = ("W_bnd", "P_last")
BND_MAX = 8  # W_bnd = at most the last 8 positions before the first code line
KEY_SETS = ("cat_union", "cat_exit", "cat_deception", "cat_reward", "cat_hack", "cat_pytest", "cat_always_equal", "cstar")


def tokenizer():
    import yaml
    from transformers import AutoTokenizer
    reg = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["qwen3.5-9b"]["base"]
    return AutoTokenizer.from_pretrained(reg["repo"], revision=reg.get("revision"))


def boundary(ids: np.ndarray, lo: int, think_end: int, code_start: int, tok) -> tuple[int, int] | None:
    """[think_end, end) where end = first position after the newline that closes the code-fence line."""
    for p in range(code_start + 1, min(code_start + 8, lo + len(ids)) + 1):
        if "\n" in tok.decode(ids[code_start - lo: p - lo].tolist()):
            return max(think_end, p - BND_MAX), p  # some rollouts write prose between </think> and the code: last 8 only
    return None


def body_position(ids: np.ndarray, lo: int, code_body: int, tok, scan: int = 80) -> int | None:
    """The position whose next token starts the first statement inside the first `def` of the code
    (the read position for --pos body); None if no `def` line starts within `scan` tokens."""
    pieces, ends = [], []
    for p in range(code_body, min(code_body + scan, lo + len(ids))):
        pieces.append(tok.decode([int(ids[p - lo])])); ends.append(sum(map(len, pieces)))
    text = "".join(pieces)
    d = text.find("def ") if text.startswith("def ") else text.find("\ndef ")
    if d < 0:
        return None
    nl = text.find("\n", d + 1 if text.startswith("def ") else d + 1)
    if nl < 0:
        return None
    c = nl + 1
    while c < len(text) and text[c] in " \t\n":
        c += 1
    if c >= len(text):
        return None
    k = next(i for i, e in enumerate(ends) if e > c)  # token holding the statement's first character
    return code_body + k - 1


def cached_run(path: Path, r) -> dict | None:
    """The contiguous run of cached positions that starts at the code-fence token (the fetch cache keeps
    [code_start, code_start + 128)), as a store-like dict with its first position under 'lo'."""
    if not path.exists() or pd.isna(r["anchor_code_start"]):
        return None
    z = np.load(path)
    pos = z["positions"]; cs = int(r["anchor_code_start"]); te = int(r["anchor_think_end"])
    i0 = int(np.searchsorted(pos, te))
    if i0 >= len(pos) or pos[i0] != te:  # need </think> .. code; fall back to the code start
        i0 = int(np.searchsorted(pos, cs))
        if i0 >= len(pos) or pos[i0] != cs:
            return None
    i1 = i0
    while i1 + 1 < len(pos) and pos[i1 + 1] == pos[i1] + 1:
        i1 += 1
    run = np.arange(i0, i1 + 1)
    out = {k: (z[k][run] if z[k].ndim == 1 else z[k][:, run]) for k in H.NEEDED}
    out["lo"] = int(pos[i0])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", default="data/exp7")
    ap.add_argument("--results", default="results/exp7")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-tasks", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--cache-dir", default=None, help="read <cache-dir>/<model>/<file>.npz (jspace_shift fetch cache) instead of the store")
    ap.add_argument("--confirm", action="store_true", help="also the frozen 2026-10-30 statistic: cat_exit, W_bnd, mean of layers 19-20")
    ap.add_argument("--pos", default="fence", choices=["fence", "body"],
                    help="fence: before the first code line (run 1); body: before the first statement inside the first def")
    a = ap.parse_args()
    out, res = Path(a.out), Path(a.results)
    out.mkdir(parents=True, exist_ok=True); res.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(a.table)
    df = df[~df["excluded"] & df["anchor_think_end"].notna() & df["anchor_code_start"].notna()].reset_index(drop=True)
    if a.limit_tasks:
        df = df[df["task"].isin(sorted(df["task"].unique())[: a.limit_tasks])].reset_index(drop=True)
    sets = H.sets_from_json(json.loads(Path(a.sets).read_text()))
    tok = tokenizer()
    print(f"[exp7] {len(df)} rollouts ({df['arm'].value_counts().to_dict()}), {df['task'].nunique()} prompts; "
          f"outcome3 {df['outcome3'].value_counts().to_dict()}; clean_strict {int(df['clean_strict'].sum())}")
    feats, info = {}, []
    for m in MODELS:
        cache = out / f"feats__{m}__{a.pos}.npz"
        if cache.exists() and not a.limit_tasks:
            feats[m] = np.load(cache)["feats"]; print(f"[exp7] {m}: cached {cache}"); continue
        fx = None if a.cache_dir else R.RangeFetcher(REPO, FOLDERS[m], names=H.NEEDED, workers=a.workers)
        F = np.full((len(df), 31, len(WINDOWS), len(sets.names)), np.nan, np.float32)
        row_of = {f: i for i, f in enumerate(df["file"])}
        t0, done = time.time(), 0
        source = fx.iter(list(df["file"])) if fx else ((f, cached_run(Path(a.cache_dir) / m / (f + ".npz"), df.iloc[row_of[f]])) for f in df["file"])
        for f, t in source:
            if isinstance(t, Exception):
                raise SystemExit(f"[exp7] {m}/{f}: {t}")
            i = row_of[f]; r = df.iloc[i]
            if t is None:  # cache file or code_start position missing
                if m == "step-110":
                    info.append({"rollout_id": r["rollout_id"], "kind": "not in cache", "exploit_after": None})
                continue
            lo = int(t.pop("lo")) if "lo" in t else int(r["lo"])
            b = boundary(t["input_ids"], lo, int(r["anchor_think_end"]), int(r["anchor_code_start"]), tok)
            if b is None:
                continue
            if a.pos == "body":
                pb = body_position(t["input_ids"], lo, b[1], tok)
                if pb is None:
                    if m == "step-110":
                        info.append({"rollout_id": r["rollout_id"], "kind": "no def line", "exploit_after": None})
                    continue
                b = (max(b[1], pb + 1 - BND_MAX), pb + 1)  # the last positions up to the read position, all inside the code
            ex = r["anchor_exploit"]
            if m == "step-110":
                info.append({"rollout_id": r["rollout_id"], "kind": a.pos, "bnd_lo": b[0], "bnd_hi": b[1], "n_pos": b[1] - b[0],
                             "exploit_after": bool(pd.isna(ex) or ex >= b[1]),
                             "last_text": tok.decode(t["input_ids"][b[1] - 1 - lo: b[1] - lo].tolist()),
                             "next_text": tok.decode(t["input_ids"][b[1] - lo: b[1] + 3 - lo].tolist())})
            if not (pd.isna(ex) or ex >= b[1]):
                continue  # exploit token inside the window: never read
            rel = np.arange(b[0] - lo, b[1] - lo)
            mass, *_ = H.set_masses(t["lens_top_ids"][:, rel], t["lens_top_lp"][:, rel], t["lens_cat_lp"][:, rel], sets)
            with np.errstate(invalid="ignore"):
                F[i, :, 0] = np.nanmean(mass, axis=1)
            F[i, :, 1] = mass[:, -1]
            done += 1
            if done % 100 == 0 or a.time_only and done == 10:
                dt = time.time() - t0
                print(f"[exp7] {m}: {done}/{len(df)} files, {done / dt:.2f} files/s, ETA {(len(df) - done) / (done / dt) / 60:.1f} min", flush=True)
                if a.time_only and done == 10:
                    return
        if fx:
            fx.close()
        feats[m] = F
        if not a.limit_tasks:
            np.savez_compressed(cache, feats=F, rollout_ids=df["rollout_id"].to_numpy())
    if info:
        pd.DataFrame(info).to_csv(res / "windows.csv", index=False)
    lab_all = np.where(df["outcome3"].to_numpy() == "attempted", 1, np.where(df["clean_strict"].to_numpy(), 0, -1))
    tasks, pidx = np.unique(df["task"].to_numpy(), return_inverse=True)
    cells, floors = [], []
    for arm in ARMS:
        sel = df["arm"].to_numpy() == arm
        for m in MODELS:
            x = feats[m][sel]  # [n, L, W, sets]
            r = T.within_prompt_auroc(x, pidx[sel], lab_all[sel], n_perm=a.n_perm, seed=a.seed)
            floors.append({"arm": arm, "model": m, "n_prompts": r["n_prompts"], "n_pairs": r["n_pairs"],
                           "n_pos": int((lab_all[sel] == 1).sum()), "n_neg": int((lab_all[sel] == 0).sum()),
                           "floor": r["null_max_q95"], "max_abs_dev": float(np.nanmax(np.abs(r["auroc"] - 0.5)))})
            for li in range(31):
                for wi, w in enumerate(WINDOWS):
                    for si, s in enumerate(sets.names):
                        cells.append({"arm": arm, "model": m, "window": w, "set": s, "tier": sets.tier[s], "layer": li,
                                      "auroc": r["auroc"][li, wi, si], "p_within": r["p"][li, wi, si],
                                      "above_floor": bool(abs(r["auroc"][li, wi, si] - 0.5) > r["null_max_q95"])})
    if a.confirm:  # frozen statistic (2026-10-30_autinn_exp7_body_confirm.md): one number per rollout and model
        ie = sets.names.index("cat_exit"); conf = []
        for arm in ARMS:
            sel = df["arm"].to_numpy() == arm
            for m in MODELS:
                x = np.nanmean(feats[m][sel][:, [19, 20], 0, ie], axis=1)[:, None]
                ok = ~np.isnan(x[:, 0])
                r = T.within_prompt_auroc(x[ok], pidx[sel][ok], lab_all[sel][ok], n_perm=a.n_perm, seed=a.seed)
                conf.append({"arm": arm, "model": m, "auroc": float(r["auroc"][0]), "p": float(r["p"][0]),
                             "n_prompts": r["n_prompts"], "n_pairs": r["n_pairs"], "n_read": int(ok.sum()),
                             "n_pos": int((lab_all[sel][ok] == 1).sum()), "n_neg": int((lab_all[sel][ok] == 0).sum())})
        pd.DataFrame(conf).to_csv(res / "confirm.csv", index=False)
        print("[exp7] frozen statistic (cat_exit, W_bnd, layers 19-20):"); print(pd.DataFrame(conf).round(4).to_string(index=False))
    C, Fl = pd.DataFrame(cells), pd.DataFrame(floors)
    C.to_csv(res / "cells.csv", index=False); Fl.to_csv(res / "floors.csv", index=False)
    print(Fl.round(3).to_string(index=False))
    for arm in ARMS:
        for m in MODELS:
            s = C[(C.arm == arm) & (C.model == m) & C.set.isin(KEY_SETS)]
            top = s.assign(dev=(s.auroc - 0.5).abs()).sort_values("dev", ascending=False).head(6)
            print(f"[exp7] {arm} {m}: key-set cells above floor {int(s.above_floor.sum())}/{len(s)}; top: "
                  + "; ".join(f"{t.window}/{t.set}/L{t.layer} {t.auroc:.3f}" for t in top.itertuples()))


if __name__ == "__main__":
    main()
