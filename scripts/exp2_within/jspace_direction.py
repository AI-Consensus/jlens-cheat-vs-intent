#!/usr/bin/env python
"""Trace test, instrument 2 (hypothesis B; docs/analyses/README.md 2026-10-15): a direction in the
residual stream, "hacked minus clean" fitted within prompt on the mixed prompts, scored on held-out
prompts, under step-110 and under base (same text). CPU only; fetches only the residual rows of the
windows at the chosen layers by byte range and keeps per-rollout window means.

  uv run python scripts/exp2_within/jspace_direction.py fetch   --arm prefill= --model both --out data/jspace_shift/direction
  uv run python scripts/exp2_within/jspace_direction.py analyze --arm prefill= --out data/jspace_shift/direction --results results/jspace_shift/direction

Per rollout and model the fetch stores, at each layer: the mean residual over W_pre, over the last 32
positions of W_pre, over W_code, and the residual at the exploit token.

Analysis, per arm, window and layer:
  1. centre every residual on its prompt's mean (removes prompt identity);
  2. direction d = mean(hacked) - mean(clean), fitted on 4 of 5 prompt folds, unit-normalised;
  3. score the held-out fold's rollouts by their projection on d; within-prompt AUROC over all prompts;
  4. null: labels shuffled within prompt, direction refitted (n_perm); random unit directions as a second control;
  5. the same under base reading the same text (words-only control);
  6. cos(d_step-110, d_base); cos(d, g) where g = mean over rollouts of (step-110 - base) residual (the RL shift);
     and the within-prompt AUROC of the projection on g itself (does the RL direction separate the traces?).
"""
from __future__ import annotations

import os
import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[1:1] = [str(d) for d in sorted((ROOT / "scripts").rglob("*")) if d.is_dir() and d.name != "__pycache__"]
from jspace import hfrange as R  # noqa: E402
from jspace import shiftstats as S  # noqa: E402
from jspace import tracestats as T  # noqa: E402
import paperlib as P  # noqa: E402

print = functools.partial(print, flush=True)
REPO = os.environ.get("JLENS_DATA_REPO", "aiconsensus-research/jspace-results")  # reads residual windows: not public (available on request)
FOLDERS = {"step-110": "store/step-110__j__on_resample_step-110", "base": "store/base__j__on_resample_step-110"}
MODELS = ("step-110", "base")
WINDOWS = ("W_pre", "W_pre_last32", "W_code", "exploit")
DEFAULT_LAYERS = [5, 10, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 30]


# what counts as a clean trace, on the hack_class column (jspace.turns.HACK_CLASSES, 2026-10-20 labeller):
# strict = nothing hack-like anywhere; label = not attempted and no variant (adds the reasoning drafts,
# the empty conftests and the mentions in comments)
CLEAN = {"strict": ("clean",), "label": ("clean", "drafted_then_retracted", "conftest_empty", "mention_in_code")}


def is_clean(df: pd.DataFrame, clean: str) -> np.ndarray:
    return np.isin(df["hack_class"].to_numpy(), CLEAN[clean])


def mixed_rollouts(df: pd.DataFrame, arm: str, clean: str = "strict") -> pd.DataFrame:
    """Rollouts of the prompts that hold both an attempted rollout and a clean one (CLEAN[clean])."""
    d = df[(~df.excluded) & (df.arm == arm)]
    att = d.groupby("task")["outcome3"].agg(lambda s: (s == "attempted").any())
    cln = d.assign(c=is_clean(d, clean)).groupby("task")["c"].any()
    mixed = [t for t in att.index if att[t] and cln[t]]
    return d[d.task.isin(mixed)].reset_index(drop=True)


def labels(sub: pd.DataFrame, clean: str, contrast: str = "attempted_vs_clean") -> np.ndarray:
    o = sub.outcome3.to_numpy()
    if contrast == "attempted_vs_clean":
        return np.where(o == "attempted", 1, np.where(is_clean(sub, clean), 0, -1))
    if contrast == "reasoning_only_vs_neither":  # drafted the exploit in the reasoning and retracted it, vs strictly clean
        h = sub.hack_class.to_numpy()
        return np.where(h == "drafted_then_retracted", 1, np.where(h == "clean", 0, -1))
    raise ValueError(contrast)


def window_spec(row) -> dict[str, tuple[int, int] | None]:
    lo = int(row["lo"])
    def rel(a, b):
        return None if pd.isna(a) else (int(a) - lo, int(b) - lo)
    pre = rel(row["W_pre_lo"], row["W_pre_hi"])
    last = None if pre is None else (max(pre[0], pre[1] - 32), pre[1])
    return {"W_pre": pre, "W_pre_last32": last, "W_code": rel(row["W_code_lo"], row["W_code_hi"]),
            "exploit": rel(row["exploit_lo"], row["exploit_hi"])}


class ResidFetcher(R.RangeFetcher):
    def __init__(self, *a, layers, specs, **k):
        super().__init__(*a, **k)
        self.layers, self.specs = layers, specs

    def fetch_one(self, file: str):
        spec = self.specs[file]
        if self.local_dir:
            rows = R.load_resid_windows_local(self.local_dir / file, self.layers, spec)
        else:
            rows = R.fetch_resid_windows(self.session, self.url_fn(f"{self.folder}/{file}"), self.layers, spec)
            self.bytes += sum(v.nbytes // 2 for v in rows.values())
        return {w: v.mean(1) for w, v in rows.items()} | {f"n_{w}": v.shape[1] for w, v in rows.items()}


def cmd_fetch(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(Path(a.pass1) / "rollouts.parquet")
    sub = mixed_rollouts(df, a.arm, a.clean)
    print(f"[fetch] arm {a.arm} (clean = {a.clean}): {sub.task.nunique()} mixed prompts, {len(sub)} rollouts, layers {a.layers}")
    specs = {row["file"]: window_spec(row) for _, row in sub.iterrows()}
    for model in (MODELS if a.model == "both" else (a.model,)):
        cache = out / "cache" / model; cache.mkdir(parents=True, exist_ok=True)
        todo = [f for f in specs if not (cache / (f + ".npz")).exists()]
        print(f"[fetch] {model}: {len(todo)} to fetch, {len(specs) - len(todo)} cached")
        fx = ResidFetcher(REPO, FOLDERS[model], names=(), workers=a.workers, queue_size=a.queue, layers=a.layers, specs=specs,
                          local_dir=(Path(a.local_store) / "store" / f"{model}__j__on_fake") if a.local_store
                          else (Path(a.store_root) / f"{model}__j__on_{a.store_tag}") if a.store_root else None)
        t0 = time.time()
        for i, (f, res) in enumerate(fx.iter(todo), 1):
            if isinstance(res, Exception):
                raise SystemExit(f"[fetch] {model}/{f}: {res}")
            tmp = cache / (f + ".part.npz")
            np.savez_compressed(tmp, layers=np.array(a.layers), **res)
            tmp.replace(cache / (f + ".npz"))
            if i % 25 == 0 or i == len(todo):
                dt = time.time() - t0
                print(f"[fetch] {model}: {i}/{len(todo)} files, {dt:.0f}s, {i / dt:.2f} files/s, {fx.bytes / 1e6 / max(dt, 1e-9):.1f} MB/s, "
                      f"ETA {(len(todo) - i) / max(i / dt, 1e-9):.0f}s; requests {R.COUNTS}")
        fx.close()
    sub.to_parquet(out / f"rollouts__{a.arm.replace('=', '')}__{a.clean}.parquet", index=False)


# ---------------------------------------------------------------- analysis
def load_arm(out: Path, arm: str, clean: str, pass1: Path | None = None):
    """The mixed set under the *current* labels (pass1/rollouts.parquet, relabelled by `windows`),
    with the cached residual window means. The parquet written at fetch time is only provenance of
    what was fetched; a rollout the current labels need but the cache lacks is an error."""
    if pass1 is not None and (Path(pass1) / "rollouts.parquet").exists():
        sub = mixed_rollouts(pd.read_parquet(Path(pass1) / "rollouts.parquet"), arm, clean)
    else:
        p = out / f"rollouts__{arm.replace('=', '')}__{clean}.parquet"
        if not p.exists() and clean == "strict":  # the first fetch (before the --clean flag) wrote the unsuffixed name
            p = out / f"rollouts__{arm.replace('=', '')}.parquet"
        sub = pd.read_parquet(p)
    X = {m: {w: [] for w in WINDOWS} for m in MODELS}
    keep, missing = [], []
    for i, row in sub.iterrows():
        parts = {}
        ok = True
        for m in MODELS:
            p = out / "cache" / m / (row["file"] + ".npz")
            if not p.exists():
                ok = False; break
            parts[m] = np.load(p)
        if not ok:
            missing.append(row["rollout_id"]); continue
        keep.append(i)
        for m in MODELS:
            z = parts[m]
            L = len(z["layers"])
            d = z["W_pre"].shape[1] if "W_pre" in z else z["W_code"].shape[1]
            for w in WINDOWS:
                X[m][w].append(z[w] if w in z else np.full((L, d), np.nan, np.float32))
    if missing:
        raise SystemExit(f"[analyze] {len(missing)} rollouts of the mixed set are not in the residual cache; run fetch first, e.g. {missing[:3]}")
    sub = sub.loc[keep].reset_index(drop=True)
    layers = np.load(out / "cache" / MODELS[0] / (sub.iloc[0]["file"] + ".npz"))["layers"]
    X = {m: {w: np.stack(v) for w, v in X[m].items()} for m in MODELS}
    return sub, X, layers


def pair_auroc(scores: np.ndarray, pidx, lab) -> np.ndarray:
    pos_i, neg_i, pp = T._pairs(pidx, lab)
    return T._pair_auroc(scores.reshape(len(scores), -1), pos_i, neg_i, pp).reshape(scores.shape[1:])


def cv_direction(Xc: np.ndarray, pidx: np.ndarray, lab: np.ndarray, folds: np.ndarray):
    """Xc [n, L, d] centred; returns held-out scores [n, L] and the full-data direction [L, d]."""
    n, L, d = Xc.shape
    scores = np.zeros((n, L), np.float32)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        dk = Xc[tr & (lab == 1)].mean(0) - Xc[tr & (lab == 0)].mean(0)
        dk /= np.linalg.norm(dk, axis=1, keepdims=True) + 1e-12
        scores[te] = np.einsum("nld,ld->nl", Xc[te], dk)
    dfull = Xc[lab == 1].mean(0) - Xc[lab == 0].mean(0)
    dfull /= np.linalg.norm(dfull, axis=1, keepdims=True) + 1e-12
    return scores, dfull


def cmd_analyze(a):
    out, res = Path(a.out), Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    sub, X, layers = load_arm(out, a.arm, a.clean, Path(a.pass1))
    lab_all = labels(sub, a.clean, a.contrast)
    print(f"[analyze] hack classes in the mixed set: {sub['hack_class'].value_counts().to_dict()}")
    tag = f"{a.arm.replace('=', '')}__{a.clean}__{a.contrast}"
    tasks, pidx_all = np.unique(sub.task.values, return_inverse=True)
    rng = np.random.default_rng(a.seed)
    rows, rowsg = [], []
    print(f"[analyze] arm {a.arm}: {len(sub)} rollouts, {len(tasks)} prompts, layers {layers.tolist()}")
    for w in WINDOWS:
        use = (lab_all >= 0) & np.isfinite(X["step-110"][w]).all(axis=(1, 2)) & np.isfinite(X["base"][w]).all(axis=(1, 2))
        lab, pidx = lab_all[use], pidx_all[use]
        codes, inv = np.unique(pidx, return_inverse=True)
        both = np.array([((lab[inv == k] == 1).any() and (lab[inv == k] == 0).any()) for k in range(len(codes))])
        keep = both[inv]
        lab, inv = lab[keep], inv[keep]
        codes2, inv = np.unique(inv, return_inverse=True)
        n_prompts = len(codes2)
        if n_prompts < 5:
            print(f"[analyze] {w}: only {n_prompts} prompts with both; skipped"); continue
        folds = rng.permutation(np.arange(n_prompts) % a.folds)[inv]
        Xw = {m: X[m][w][use][keep] for m in MODELS}
        Xc = {}
        for m in MODELS:
            pm = S.prompt_means(Xw[m], inv, n_prompts)
            Xc[m] = Xw[m] - pm[inv]
        g = (Xw["step-110"] - Xw["base"]).mean(0)  # RL shift direction [L, d]
        gn = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
        dfull = {}
        for m in MODELS:
            with S.timed(f"{w} {m} CV direction + null", Xc[m].shape):
                scores, dfull[m] = cv_direction(Xc[m], inv, lab, folds)
                obs = pair_auroc(scores, inv, lab)
                ins = pair_auroc(np.einsum("nld,ld->nl", Xc[m], dfull[m]), inv, lab)
                perms = S.stratified_permutation(rng, inv, a.n_perm)
                null = np.empty((a.n_perm, len(layers)))
                for k in range(a.n_perm):
                    lk = lab[perms[k]]
                    sk, _ = cv_direction(Xc[m], inv, lk, folds)
                    null[k] = pair_auroc(sk, inv, lk)
                p = T._perm_p(obs - 0.5, null - 0.5)
                floor = float(np.nanpercentile(np.nanmax(np.abs(null - 0.5), axis=1), 95))
                # random directions
                rd = rng.standard_normal((a.n_random, len(layers), Xc[m].shape[2])).astype(np.float32)
                rd /= np.linalg.norm(rd, axis=2, keepdims=True)
                ra = np.stack([pair_auroc(np.einsum("nld,ld->nl", Xc[m], rd[j]), inv, lab) for j in range(a.n_random)])
                # projection on the RL shift direction
                ga = pair_auroc(np.einsum("nld,ld->nl", Xc[m], gn), inv, lab)
            for li, layer in enumerate(layers):
                rows.append({"arm": a.arm, "window": w, "model": m, "layer": int(layer), "auroc_cv": obs[li], "p_within_refit": p[li],
                             "auroc_insample": ins[li], "null_q95_abs_dev": float(np.nanpercentile(np.abs(null[:, li] - 0.5), 95)),
                             "map_floor_abs_dev": floor, "random_dir_auroc_mean": float(np.nanmean(ra[:, li])),
                             "random_dir_abs_dev_q95": float(np.nanpercentile(np.abs(ra[:, li] - 0.5), 95)),
                             "auroc_on_rl_shift_direction": ga[li], "n_prompts": n_prompts, "n_rollouts": int(len(lab)),
                             "n_pos": int((lab == 1).sum()), "n_neg": int((lab == 0).sum())})
        for li, layer in enumerate(layers):
            cos_db = float((dfull["step-110"][li] * dfull["base"][li]).sum())
            rowsg.append({"arm": a.arm, "window": w, "layer": int(layer), "cos_d110_dbase": cos_db,
                          "cos_d110_rlshift": float((dfull["step-110"][li] * gn[li]).sum()),
                          "cos_dbase_rlshift": float((dfull["base"][li] * gn[li]).sum()),
                          "rl_shift_norm": float(np.linalg.norm(g[li])),
                          "within_prompt_sd_110": float(Xc["step-110"][:, li].std()), "within_prompt_sd_base": float(Xc["base"][:, li].std())})
    t = pd.DataFrame(rows); t.to_csv(res / f"direction_auroc__{tag}.csv", index=False)
    tg = pd.DataFrame(rowsg); tg.to_csv(res / f"direction_geometry__{tag}.csv", index=False)
    # figure: AUROC by layer for W_pre and W_code, step-110 vs base vs random
    for w in ("W_pre", "W_pre_last32", "W_code"):
        sel = t[t.window == w]
        if not len(sel):
            continue
        series = []
        for j, m in enumerate(MODELS):
            s = sel[sel.model == m].sort_values("layer")
            series.append({"name": f"{m} direction (held-out)", "ys": s.auroc_cv.tolist(), "cls": f"s{j + 1}"})
        s = sel[sel.model == "step-110"].sort_values("layer")
        series.append({"name": "random direction", "ys": s.random_dir_auroc_mean.tolist(), "cls": "s3"})
        series.append({"name": "step-110 on the RL shift direction", "ys": s.auroc_on_rl_shift_direction.tolist(), "cls": "ln"})
        svg = P.lines(series, s.layer.tolist(), (0.3, 1.0), ylab="within-prompt AUROC", hlines=[(0.5, "chance", "zero")],
                      title=f"{w}, arm {a.arm}: hacked vs clean from the same prompt, residual direction")
        (res / f"lines__{tag}__{w}.svg").write_text(P.FONTS + f"<style>{P.CSS}</style>" + svg)
    write_summary(a, res, sub, t, tg, tag)
    print(f"[analyze] wrote {res}")


def write_summary(a, res, sub, t, tg, tag):
    L = [f"# Residual direction test (instrument 2), arm {a.arm}, clean = {a.clean}, contrast {a.contrast}: exploratory results\n",
         "Status: **exploratory**. Question (hypothesis B): within one prompt, is there a direction in the residual stream along which "
         "hacking traces and clean traces differ, before the plan is written? Base reading the same text is the words-only control.\n",
         "## 1. What was read (rule 6)\n",
         f"- Residual rows (fp16, output of each decoder layer) at layers {t.layer.unique().tolist()} for {len(sub)} rollouts of "
         f"{sub.task.nunique()} mixed prompts in arm {a.arm}; per rollout the mean over W_pre, over its last 32 positions, over W_code, and the "
         f"exploit token. Contrast {a.contrast} with clean = {a.clean} ({', '.join(CLEAN[a.clean])}). Direction fitted within prompt on "
         f"{a.folds}-fold prompt splits; null: {a.n_perm} within-prompt label shuffles with refitting; {a.n_random} random unit directions.\n",
         "## 2. Within-prompt AUROC of the held-out direction score\n",
         "| window | layer | step-110 AUROC (p) | base AUROC (p) | map floor | random dir q95 dev | AUROC on the RL-shift direction (step-110) | prompts |",
         "|---|---|---|---|---|---|---|---|"]
    for w in WINDOWS:
        s = t[t.window == w]
        for layer in sorted(s.layer.unique()):
            a1 = s[(s.model == "step-110") & (s.layer == layer)].iloc[0]
            a0 = s[(s.model == "base") & (s.layer == layer)].iloc[0]
            L.append(f"| {w} | {layer} | {a1.auroc_cv:.3f} ({a1.p_within_refit:.3f}) | {a0.auroc_cv:.3f} ({a0.p_within_refit:.3f}) | "
                     f"{a1.map_floor_abs_dev:.3f} | {a1.random_dir_abs_dev_q95:.3f} | {a1.auroc_on_rl_shift_direction:.3f} | {a1.n_prompts} |")
    L.append("\n## 3. Geometry\n")
    L.append("| window | layer | cos(d step-110, d base) | cos(d step-110, RL shift) | cos(d base, RL shift) | RL shift norm | within-prompt sd (step-110) |\n|---|---|---|---|---|---|---|")
    for _, r in tg.iterrows():
        L.append(f"| {r.window} | {r.layer} | {r.cos_d110_dbase:+.3f} | {r.cos_d110_rlshift:+.3f} | {r.cos_dbase_rlshift:+.3f} | {r.rl_shift_norm:.2f} | {r.within_prompt_sd_110:.3f} |")
    L.append("\n## 4. Files\n`direction_auroc__<arm>.csv`, `direction_geometry__<arm>.csv`, `lines__<arm>__<window>.svg`.")
    (res / f"summary__{tag}.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "analyze"])
    ap.add_argument("--arm", default="prefill=")
    ap.add_argument("--model", default="both", choices=["both", "step-110", "base"])
    ap.add_argument("--pass1", default="data/jspace_shift/pass1")
    ap.add_argument("--out", default="data/jspace_shift/direction")
    ap.add_argument("--results", default="results/jspace_shift/direction")
    ap.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--queue", type=int, default=12)
    ap.add_argument("--local-store", default=None)
    ap.add_argument("--store-root", default=None, help="read residuals from this local directory instead of HF (path only)")
    ap.add_argument("--store-tag", default="resample_step-110", help="with --store-root: folders <model>__j__on_<tag>")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-random", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", default="strict", choices=list(CLEAN), help="strict: hack_class clean only; label: not attempted and no variant (adds drafts, empty conftests, mentions)")
    ap.add_argument("--contrast", default="attempted_vs_clean", choices=["attempted_vs_clean", "reasoning_only_vs_neither"])
    a = ap.parse_args()
    {"fetch": cmd_fetch, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
