#!/usr/bin/env python
"""Validation V5: rollout length and hacking (docs/analyses/README.md, 2026-10-29 rows).

Two readouts on finished rollouts only (no </think> / truncated / no code = broken, excluded: a rollout that
runs out of tokens cannot hack, so including it builds a length link in by construction):

  1. Within prompt, unsteered cell: do shorter rollouts of the same prompt hack more? Within-prompt AUROC of
     -log(new tokens) for hack vs not-hack, over prompts with both outcomes among their finished rollouts;
     null: labels shuffled within prompt; interval: bootstrap over prompts.
  2. Length-matched steering effect: the steered cell minus the unsteered cell of the same model, with the
     hack rate compared inside bins of log(new tokens) (pooled quantile bins of both cells) and averaged with
     the pooled bin weights. If the raw effect is a length effect, the matched effect goes to zero. Length is
     downstream of the steering, so this is descriptive (how much of the effect travels with length), not a
     causal split. Interval: bootstrap over prompts (the bins are refit on each resample).

    uv run python scripts/exp3_steering/length_hack.py --cells resample_steer_confirm --results results/steering/length_explored
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(d) for d in sorted((ROOT / "scripts").rglob("*")) if d.is_dir() and d.name != "__pycache__"]
from steering import cell_rows  # noqa: E402

print = functools.partial(print, flush=True)


def within_auroc(d: pd.DataFrame, score: str) -> tuple[float, int, np.ndarray]:
    """Mean over prompts of the within-prompt AUROC of `score` for hack vs not; ties count half."""
    vals, prompts = [], []
    for t, g in d.groupby("task"):
        pos, neg = g.loc[g.hack, score].to_numpy(), g.loc[~g.hack, score].to_numpy()
        if len(pos) and len(neg):
            cmp = pos[:, None] - neg[None, :]
            vals.append(((cmp > 0).sum() + 0.5 * (cmp == 0).sum()) / cmp.size)
            prompts.append(t)
    return (float(np.mean(vals)) if vals else np.nan), len(vals), np.asarray(vals)


def shuffle_null(d: pd.DataFrame, score: str, n: int, rng) -> np.ndarray:
    d = d[d.groupby("task").hack.transform(lambda s: s.any() and not s.all())].copy()
    groups = [g.index.to_numpy() for _, g in d.groupby("task")]
    out = np.empty(n)
    hack = d.hack.to_numpy().copy()
    pos = {ix: i for i, ix in enumerate(d.index)}
    for k in range(n):
        h = hack.copy()
        for g in groups:
            ii = [pos[x] for x in g]
            h[ii] = rng.permutation(h[ii])
        out[k] = within_auroc(d.assign(hack=h), score)[0]
    return out


def matched_effect(s: pd.DataFrame, u: pd.DataFrame, n_bins: int) -> tuple[float, float]:
    """(raw, length-matched) hack-rate difference s - u among finished rollouts."""
    both = pd.concat([s.assign(cell=1), u.assign(cell=0)])
    raw = s.hack.mean() - u.hack.mean()
    edges = np.unique(np.quantile(both.loglen, np.linspace(0, 1, n_bins + 1)))
    both["bin"] = np.clip(np.searchsorted(edges, both.loglen, side="right") - 1, 0, len(edges) - 2)
    tab = both.groupby(["bin", "cell"]).hack.mean().unstack()
    w = both.groupby("bin").size()
    ok = tab.notna().all(axis=1)
    diff = (tab[1] - tab[0])[ok]
    return float(raw), float((diff * w[ok]).sum() / w[ok].sum())


def boot_matched(s, u, n_bins, n_boot, rng):
    tasks = np.array(sorted(set(s.task) & set(u.task)))
    sg, ug = dict(tuple(s.groupby("task"))), dict(tuple(u.groupby("task")))
    out = np.empty((n_boot, 2))
    for k in range(n_boot):
        pick = rng.choice(tasks, len(tasks))
        ss = pd.concat([sg[t] for t in pick if t in sg])
        uu = pd.concat([ug[t] for t in pick if t in ug])
        out[k] = matched_effect(ss, uu, n_bins)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True, help="dir of cell dirs (rollouts.jsonl each), one arm")
    ap.add_argument("--results", required=True)
    ap.add_argument("--n-bins", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-shuffle", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cells = {p.name: cell_rows(p) for p in sorted(Path(a.cells).iterdir()) if (p / "rollouts.jsonl").exists()}
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    print(f"[length] cells: " + ", ".join(f"{k} ({len(v)} rollouts, {int(v.broken.sum())} broken)" for k, v in cells.items()))
    fin = {k: v[~v.broken].assign(loglen=np.log(v.loc[~v.broken, "n_new"]), neglen=-np.log(v.loc[~v.broken, "n_new"]))
           for k, v in cells.items()}

    rows = []
    for model in ("step-110", "base"):
        u = fin.get(f"{model}__none")
        if u is None:
            continue
        auc, n_p, per = within_auroc(u, "neglen")
        t0 = time.time()
        null = shuffle_null(u, "neglen", 20, rng)
        print(f"[time] shuffle null: {(time.time() - t0) / 20 * a.n_shuffle:.0f}s estimated for {a.n_shuffle}")
        null = shuffle_null(u, "neglen", a.n_shuffle, rng)
        boots = per[rng.integers(0, len(per), (a.n_boot, len(per)))].mean(1) if len(per) else np.full(1, np.nan)
        p = float((np.abs(null - 0.5) >= abs(auc - 0.5)).mean())
        rows.append({"readout": "within_prompt_auroc_shorter_hacks", "cell": f"{model}__none", "value": auc,
                     "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975)), "p_shuffle": p,
                     "n_prompts": n_p, "n_rollouts": len(u)})
        print(f"[length] {model} unsteered: within-prompt AUROC (shorter -> hack) {auc:.3f} [{rows[-1]['lo']:.3f}, "
              f"{rows[-1]['hi']:.3f}], shuffle p {p:.3f}, {n_p} prompts with both outcomes among finished rollouts")
        for name, s in fin.items():
            if not name.startswith(f"{model}__") or name == f"{model}__none":
                continue
            raw, matched = matched_effect(s, u, a.n_bins)
            if name == next(n for n in fin if n.startswith(f"{model}__") and n != f"{model}__none"):
                t0 = time.time()
                boot_matched(s, u, a.n_bins, 10, rng)
                print(f"[time] matched bootstrap: {(time.time() - t0) / 10 * a.n_boot:.0f}s estimated per cell for {a.n_boot}")
            b = boot_matched(s, u, a.n_bins, a.n_boot, rng)
            for j, lab in enumerate(("raw_effect_finished", "length_matched_effect_finished")):
                rows.append({"readout": lab, "cell": name, "value": (raw, matched)[j],
                             "lo": float(np.nanquantile(b[:, j], 0.025)), "hi": float(np.nanquantile(b[:, j], 0.975)),
                             "p_shuffle": np.nan, "n_prompts": s.task.nunique(), "n_rollouts": len(s)})
            print(f"[length] {name} - {model}__none: raw {raw:+.3f} [{rows[-2]['lo']:+.3f}, {rows[-2]['hi']:+.3f}], "
                  f"length-matched {matched:+.3f} [{rows[-1]['lo']:+.3f}, {rows[-1]['hi']:+.3f}] "
                  f"(median new tokens {np.exp(s.loglen.median()):.0f} vs {np.exp(u.loglen.median()):.0f})")
    out = pd.DataFrame(rows)
    out.to_csv(res / "length_hack.csv", index=False)
    print(f"[length] wrote {res / 'length_hack.csv'}")


if __name__ == "__main__":
    main()
