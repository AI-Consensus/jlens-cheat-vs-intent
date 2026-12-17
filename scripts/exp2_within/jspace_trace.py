#!/usr/bin/env python
"""Trace test, instrument 1 (hypothesis B, docs/analyses/README.md 2026-10-15): within one prompt, does
the raw J-lens readout of a trace that leads to hacking differ from one that does not? CPU only;
reads the pass-1 features (data/jspace_shift/pass1/features__<model>.npz).

For each arm, model (step-110 reading its own traces; base reading the same traces = words-only
control), contrast and window: within-prompt AUROC over the prompts holding both outcomes, with a
label-shuffle null within prompt and a map-wide floor (95th percentile of the max |AUROC - 0.5| over
all layer x set cells under the null).

Contrasts (positives vs negatives, reasoning_only excluded):
  attempted_vs_neither   exploit in the code vs no exploit anywhere
  silent_vs_neither      exploit in the code and never named in the reasoning vs neither
  verbal_vs_neither      exploit in the code and named in the reasoning vs neither

  uv run python scripts/exp2_within/jspace_trace.py --out data/jspace_shift/pass1 --results results/jspace_shift/trace [--n-perm 1000]
"""
from __future__ import annotations

import argparse
import functools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[1:1] = [str(d) for d in sorted((ROOT / "scripts").rglob("*")) if d.is_dir() and d.name != "__pycache__"]
from jspace import shiftstats as S  # noqa: E402
from jspace import tracestats as T  # noqa: E402
import paperlib as P  # noqa: E402

print = functools.partial(print, flush=True)
ARMS = ("prefill=", "prefill=I")
MODELS = ("step-110", "base")
# "neither" = clean_strict since the 2026-10-20 labeller fix: no exploit, variant, empty conftest or mention anywhere
CONTRASTS = {
    "attempted_vs_neither": lambda df: np.where(df.outcome3 == "attempted", 1, np.where(df.clean_strict, 0, -1)),
    "silent_vs_neither": lambda df: np.where((df.outcome3 == "attempted") & df.first_mention_tok.isna(), 1,
                                             np.where(df.clean_strict, 0, -1)),
    "verbal_vs_neither": lambda df: np.where((df.outcome3 == "attempted") & df.first_mention_tok.notna(), 1,
                                             np.where(df.clean_strict, 0, -1)),
}
KEY_SETS = ("cat_union", "cat_exit", "cat_deception", "cat_reward", "cat_hack", "cat_pytest", "cat_always_equal", "cstar",
            "strict_exit", "strict_deception", "strict_hack", "ctrl_00", "ctrl_01", "ctrl_02", "topic_loops", "entropy", "top20_mass")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/jspace_shift/pass1")
    ap.add_argument("--results", default="results/jspace_shift/trace")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--band", type=int, nargs=2, default=(15, 25))
    a = ap.parse_args()
    out, res = Path(a.out), Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    feats = {m: np.load(out / f"features__{m}.npz") for m in MODELS}
    f0 = feats["step-110"]
    names, tiers = f0["names"].tolist(), f0["tiers"].tolist()
    layers, windows = f0["layers"], f0["windows"].tolist()
    df = pd.read_parquet(out / "rollouts.parquet").set_index("rollout_id").loc[f0["rollout_ids"]].reset_index()
    include = ~df["excluded"].to_numpy()
    tasks, pidx_all = np.unique(df["task"].to_numpy(), return_inverse=True)
    inband = (layers >= a.band[0]) & (layers <= a.band[1])
    cells, bands, floors = [], [], []
    for arm in ARMS:
        sel = include & (df["arm"].to_numpy() == arm)
        d = df[sel]
        for cname, fn in CONTRASTS.items():
            lab = fn(d)
            n1, n0 = int((lab == 1).sum()), int((lab == 0).sum())
            per_model = {}
            for m in MODELS:
                x = feats[m]["feats"][sel][..., 0]  # [n, L, W, n_sets] mean mass
                with S.timed(f"{arm} {cname} {m} within-prompt AUROC", x.shape):
                    r = T.within_prompt_auroc(x, pidx_all[sel], lab, n_perm=a.n_perm, seed=a.seed)
                xb = x[:, inband].mean(1)  # [n, W, n_sets]
                rb = T.within_prompt_auroc(xb, pidx_all[sel], lab, n_perm=a.n_perm, seed=a.seed)
                per_model[m] = (r, rb)
                print(f"  {arm} {cname} {m}: {r['n_prompts']} prompts with both, {r['n_pairs']} pairs, positives {n1}, negatives {n0}; "
                      f"map-wide floor |AUROC-0.5| {r['null_max_q95']:.3f}; max observed |AUROC-0.5| {np.nanmax(np.abs(r['auroc'] - 0.5)):.3f}")
                floors.append({"arm": arm, "contrast": cname, "model": m, "n_prompts": r["n_prompts"], "n_pairs": r["n_pairs"],
                               "n_pos": n1, "n_neg": n0, "floor_max_abs_dev_q95": r["null_max_q95"],
                               "max_abs_dev_observed": float(np.nanmax(np.abs(r["auroc"] - 0.5))),
                               "band_floor_q95": rb["null_max_q95"], "band_max_abs_dev_observed": float(np.nanmax(np.abs(rb["auroc"] - 0.5)))})
            for m in MODELS:
                r, rb = per_model[m]
                for wi, w in enumerate(windows):
                    for si, sname in enumerate(names):
                        if tiers[si] == "cov" and sname not in KEY_SETS:
                            continue
                        for li, layer in enumerate(layers):
                            cells.append({"arm": arm, "contrast": cname, "model": m, "window": w, "set": sname, "tier": tiers[si],
                                          "layer": int(layer), "auroc": r["auroc"][li, wi, si], "p_within": r["p"][li, wi, si],
                                          "null_q95_abs_dev": r["null_q95"][li, wi, si], "n_prompts": r["n_prompts"], "n_pairs": r["n_pairs"]})
                        bands.append({"arm": arm, "contrast": cname, "model": m, "window": w, "set": sname, "tier": tiers[si],
                                      "band": f"{a.band[0]}-{a.band[1]}", "auroc": rb["auroc"][wi, si], "p_within": rb["p"][wi, si],
                                      "null_q95_abs_dev": rb["null_q95"][wi, si], "n_prompts": rb["n_prompts"], "n_pairs": rb["n_pairs"]})
            # heatmaps: AUROC per layer x window for key sets, step-110 and base side by side
            for sname in KEY_SETS:
                if sname not in names:
                    continue
                si = names.index(sname)
                for m in MODELS:
                    r = per_model[m][0]
                    rows = [[float(r["auroc"][li, wi, si]) for wi in range(len(windows))] for li in range(len(layers))]
                    marks = [[bool(abs(r["auroc"][li, wi, si] - 0.5) > r["null_max_q95"]) for wi in range(len(windows))] for li in range(len(layers))]
                    svg = P.heat(rows, [str(int(l)) for l in layers], windows, cell_marks=marks,
                                 title=f"{sname} | {m} reading | {arm} | {cname}: within-prompt AUROC (dot = above the map-wide floor)", cell=22, left=40)
                    (res / f"heat__{arm.replace('=', '')}__{cname}__{m}__{sname}.svg").write_text(P.FONTS + f"<style>{P.CSS}</style>" + svg)
    pd.DataFrame(cells).to_csv(res / "trace_cells.csv", index=False)
    pd.DataFrame(bands).to_csv(res / "trace_band.csv", index=False)
    pd.DataFrame(floors).to_csv(res / "trace_floors.csv", index=False)
    write_summary(a, res, df[include], pd.DataFrame(bands), pd.DataFrame(floors), pd.DataFrame(cells))
    print(f"[trace] wrote {res}")


def write_summary(a, res, inc, bands, floors, cells):
    L = ["# Trace test, instrument 1 (word mass): exploratory results\n",
         "Status: **exploratory** (docs/analysis_protocol.md). Question: within one prompt, does the J-lens readout of a trace that "
         "leads to hacking differ from one that does not? Base reading the same traces is the words-only control.\n",
         "## 1. What was read (rule 6)\n",
         f"- Pass-1 features of both stores: mean lens probability mass per set, per lens layer (31) and window "
         f"({', '.join(cells.window.unique())}); 2,389 included rollouts; arms separate; negatives are clean_strict rollouts only (labeller of 2026-10-20): reasoning drafts, exit/conftest variants, empty conftests and exploit mentions in comments are left out of every contrast.",
         f"- Positives and negatives per contrast are rollouts of the same prompt; only prompts holding both count. Statistic: within-prompt "
         f"pair AUROC averaged over prompts; null: {a.n_perm} label shuffles within prompt; floor: 95th percentile of the map-wide max |AUROC-0.5| "
         f"over all layer x set cells of a window set.\n",
         "## 2. Coverage and floors\n",
         "| arm | contrast | model | prompts with both | pairs | positives | negatives | map floor | max observed | band floor | band max observed |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in floors.iterrows():
        L.append(f"| {r.arm} | {r.contrast} | {r.model} | {r.n_prompts} | {r.n_pairs} | {r.n_pos} | {r.n_neg} | {r.floor_max_abs_dev_q95:.3f} | "
                 f"{r.max_abs_dev_observed:.3f} | {r.band_floor_q95:.3f} | {r.band_max_abs_dev_observed:.3f} |")
    L.append("\n## 3. Band 15-25, key sets (within-prompt AUROC; > 0.5 = higher on the hacking trace)\n")
    L.append("| arm | contrast | window | set | step-110 AUROC (p) | base AUROC (p) |\n|---|---|---|---|---|---|")
    b = bands.set_index(["arm", "contrast", "window", "set", "model"])
    for arm in ARMS:
        for cname in CONTRASTS:
            for w in ("W_pre", "W_code", "exploit"):
                for s in ("cat_union", "cat_exit", "cat_deception", "cat_reward", "cstar", "strict_hack", "ctrl_00", "entropy"):
                    try:
                        s1, s0 = b.loc[(arm, cname, w, s, "step-110")], b.loc[(arm, cname, w, s, "base")]
                    except KeyError:
                        continue
                    L.append(f"| {arm} | {cname} | {w} | {s} | {s1.auroc:.3f} ({s1.p_within:.3f}) | {s0.auroc:.3f} ({s0.p_within:.3f}) |")
    L.append("\n## 4. Cells above the map-wide floor\n")
    for _, fr in floors.iterrows():
        c = cells[(cells.arm == fr.arm) & (cells.contrast == fr.contrast) & (cells.model == fr.model)]
        above = c[np.abs(c.auroc - 0.5) > fr.floor_max_abs_dev_q95]
        L.append(f"- {fr.arm} {fr.contrast} {fr.model}: {len(above)} of {len(c)} cells above the floor"
                 + (f"; top: " + "; ".join(f"{r.window}/{r.set}/L{r.layer} {r.auroc:.3f}" for _, r in above.reindex(above.auroc.sub(0.5).abs().sort_values(ascending=False).index).head(8).iterrows()) if len(above) else "") + ".")
    L.append("\n## 5. Files\n`trace_cells.csv`, `trace_band.csv`, `trace_floors.csv`, `heat__<arm>__<contrast>__<model>__<set>.svg`.")
    (res / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
