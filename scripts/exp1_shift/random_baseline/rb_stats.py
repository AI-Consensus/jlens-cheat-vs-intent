"""Phase 2 statistic for the random-baseline controls (frozen entry 2026-11-13_autinn_random_baseline.md).
Input: merged rb_features output (mass_step110, mass_base [n, 2 windows, n_lists]) + pass1_b1 rollouts.parquet.
Per condition and window, exactly as jspace_shift.py stats' relative shift: per-rollout band-window mass ->
per-problem means over non-excluded rollouts -> log(mean over problems RL / mean over problems base);
95% interval from 2,000 problem-bootstrap resamples (numpy default_rng(0)) for the 7 tested lists;
rank p = (1 + #random >= list) / (N + 1) against that list's own 1,000 random lists.
  python rb_stats.py --feats merged.npz --rollouts rollouts.parquet --lists random_baseline_lists.json --out DIR
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

ARMS = {"prefill=": "natural", "prefill=I": "forced-I"}


def holm(p: np.ndarray) -> np.ndarray:
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    rx = pd.Series(x[ok]).rank().to_numpy(); ry = pd.Series(y[ok]).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True); ap.add_argument("--rollouts", required=True)
    ap.add_argument("--lists", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.feats, allow_pickle=False)
    names, wins = z["names"].tolist(), z["windows"].tolist()
    L = json.loads(Path(a.lists).read_text())
    tested = list(L["tested"])
    df = pd.read_parquet(a.rollouts).set_index("rollout_id").loc[z["rollout_ids"]].reset_index()
    include = ~df["excluded"].to_numpy()
    tasks, pidx = np.unique(df["task"].to_numpy(), return_inverse=True)
    rows, corr = [], []
    for arm, cond in ARMS.items():
        sel = include & (df["arm"].to_numpy() == arm)
        for wi, w in enumerate(wins):
            m110 = pd.DataFrame(z["mass_step110"][sel, wi, :]).groupby(pidx[sel]).mean().to_numpy()
            mb = pd.DataFrame(z["mass_base"][sel, wi, :]).groupby(pidx[sel]).mean().to_numpy()
            has = np.isfinite(m110 - mb).any(axis=1)
            m110, mb = m110[has], mb[has]
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.log(np.nanmean(m110, 0) / np.nanmean(mb, 0))
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(m110), (2000, len(m110)))
            for t in tested:
                j = names.index(t)
                rj = [k for k, n in enumerate(names) if n.startswith(t + "__r")]
                with np.errstate(divide="ignore", invalid="ignore"):
                    lrb = np.log(np.nanmean(m110[idx, j], 1) / np.nanmean(mb[idx, j], 1))
                lo, hi = np.nanpercentile(lrb, [2.5, 97.5])
                rnd = lr[rj]
                p = (1 + np.sum(rnd >= lr[j])) / (len(rnd) + 1)
                rows.append({"list": t, "size": len(L["tested"][t]["ids"]), "condition": cond, "window": w,
                             "log_ratio": lr[j], "ci_lo": lo, "ci_hi": hi, "p_rank": p,
                             "random_median": float(np.nanmedian(rnd)), "random_q95": float(np.nanpercentile(rnd, 95)),
                             "n_random": len(rnd), "n_problems": int(len(m110))})
                if w == "W_pre":  # #5: frequency / base probability vs shift across the random lists
                    freq = np.array(L["mean_log_count"][t]) if "mean_log_count" in L else None
                    basem = np.log(np.nanmean(mb, 0)[rj])
                    corr.append({"list": t, "condition": cond, "rho_logbase_vs_logratio": spearman(basem, rnd),
                                 "rho_logfreq_vs_logratio": spearman(freq, rnd) if freq is not None else np.nan})
    R = pd.DataFrame(rows)
    for cond in ARMS.values():
        for w in wins:
            s = (R["condition"] == cond) & (R["window"] == w)
            R.loc[s, "p_holm"] = holm(R.loc[s, "p_rank"].to_numpy())
    R.to_csv(out / "random_baseline.csv", index=False)
    pd.DataFrame(corr).to_csv(out / "frequency_vs_shift.csv", index=False)
    verdict = []
    for t in tested:
        def ok(w, col="p_rank"):
            s = R[(R["list"] == t) & (R["window"] == w)]
            return bool(((s[col] < 0.05) & (s["ci_lo"] > 0)).all() and len(s) == 2)
        verdict.append({"list": t, "shifted_W_pre": ok("W_pre"), "shifted_W_code": ok("W_code"),
                        "verdict": "shifted" if ok("W_pre") and not ok("W_code") else "not shifted",
                        "holm_W_pre": ok("W_pre", "p_holm")})
    pd.DataFrame(verdict).to_csv(out / "verdicts.csv", index=False)
    print(R.round(4).to_string()); print(pd.DataFrame(corr).round(3).to_string()); print(pd.DataFrame(verdict).to_string())


if __name__ == "__main__":
    main()
