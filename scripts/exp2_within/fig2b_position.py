"""Figure 2b data: core-list (cstar, 109 ids, configs/categories_v3.json) lens probability by token position
relative to the code start, step-110 vs base on the same text, both start conditions (fresh batch, base seed 1).

Reading: top-20 censored lens probability (sum of exp(top-20 log-prob) over members found in the top 20), the
same reading as Result A (jspace.shift.set_masses for censored sets; scripts/exp1_shift/random_baseline/rb_features.py),
averaged over lens layers 15-25 at each position. Data: the pass1_b1 top-20 cache on HF, which holds per rollout
[max(gen+1, end_pre-256), end_pre) and [code_start, code_start+128), where end_pre = code_start, or first
mention - 32 when the model names a cheat earlier (window_bounds). Positions between first mention - 32 and the
code start are not stored anywhere for this batch.

  python fig2b_position.py features --work W --tasks 'a||b' --out f.npz      # one shard
  python fig2b_position.py stats --feats f.npz --rollouts rollouts.parquet --out DIR [--verify-dir D]
"""
import os
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

REPO, BASE = os.environ.get("JLENS_DATA_REPO", "aiconsensus-research/jlens-reward-vs-intent"), "analysis/jspace_shift/pass1_b1"
BAND = np.arange(15, 26)
REL_LO, REL_HI = -256, 128
NREL = REL_HI - REL_LO
BIN = 32
MODELS = ("step-110", "base")
ARMS = {"prefill=": "natural", "prefill=I": "forced_I"}


def cstar_ids(cats_path):
    c = json.loads(Path(cats_path).read_text())["columns"]["cstar"]
    assert len(c["ids"]) == 109, len(c["ids"])
    return np.asarray(c["ids"], np.int64)


def per_position_mass(ids, lp, members):
    """ids, lp [31, m, 20] -> [m] mean over BAND of the top-20 mass on members."""
    i = ids[BAND].astype(np.int64)
    p = np.exp(lp[BAND].astype(np.float32))
    hit = np.isin(i, members)
    return (p * hit).sum(-1).mean(0)


def kept_mask(pos, row):
    """Positions of the two contiguous cached spans (excludes single cached anchors such as gen and exploit)."""
    gen, end_pre, code = int(row["anchor_gen"]), int(row["end_pre"]), int(row["anchor_code_start"])
    a = max(gen + 1, end_pre - 256)
    return ((pos >= a) & (pos < end_pre)) | ((pos >= code) & (pos < code + 128) & (pos < int(row["hi"])))


def cmd_features(a):
    from huggingface_hub import hf_hub_download, snapshot_download
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = hf_hub_download(REPO, f"{BASE}/rollouts.parquet", repo_type="dataset", local_dir=work)
    df = pd.read_parquet(p)
    df = df[~df["excluded"]]
    tasks = a.tasks.split("||") if a.tasks else list(dict.fromkeys(df["task"]))[: a.n_tasks]
    df = df[df["task"].isin(tasks)].reset_index(drop=True)
    pats = [f"{BASE}/cache/{m}/{f}.npz" for m in MODELS for f in df["file"]]
    snapshot_download(REPO, repo_type="dataset", allow_patterns=pats, local_dir=work, max_workers=16)
    t_dl = time.time() - t0
    members = cstar_ids(a.cats)
    out = {m: np.full((len(df), NREL), np.nan, np.float32) for m in MODELS}
    wpre = {m: np.full(len(df), np.nan) for m in MODELS}   # for the check against the stored features
    wcode = {m: np.full(len(df), np.nan) for m in MODELS}
    t1 = time.time()
    for m in MODELS:
        for r, row in df.iterrows():
            z = np.load(work / BASE / "cache" / m / (row["file"] + ".npz"))
            pos = z["positions"].astype(np.int64)
            mass = per_position_mass(z["lens_top_ids"], z["lens_top_lp"], members)
            keep = kept_mask(pos, row)
            rel = pos - int(row["anchor_code_start"])
            sel = keep & (rel >= REL_LO) & (rel < REL_HI)
            out[m][r, rel[sel] - REL_LO] = mass[sel]
            for w, dst in (("W_pre", wpre), ("W_code", wcode)):
                lo, hi = row[f"{w}_lo"], row[f"{w}_hi"]
                if pd.notna(lo) and hi > lo:
                    s = (pos >= lo) & (pos < hi)
                    dst[m][r] = mass[s].mean()
    print(f"[time] tasks {len(tasks)} rollouts {len(df)} download {t_dl:.1f}s compute {time.time()-t1:.1f}s", flush=True)
    np.savez_compressed(a.out, rel_step110=out["step-110"], rel_base=out["base"], rollout_ids=np.array(df["rollout_id"].tolist(), dtype=str),
                        wpre_step110=wpre["step-110"], wpre_base=wpre["base"],
                        wcode_step110=wcode["step-110"], wcode_base=wcode["base"])


def problem_means(x, pidx, n):
    """x [n_roll, k] -> [n, k] nanmean over each problem's rollouts."""
    f = np.isfinite(x)
    ind = np.zeros((n, len(x))); ind[pidx, np.arange(len(x))] = 1
    s = ind @ np.where(f, x, 0.0); c = ind @ f.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / c, np.nan), c


def bin_rollouts(x, width):
    """[n_roll, NREL] -> [n_roll, NREL // width] nanmean within rollout and bin."""
    y = x.reshape(len(x), NREL // width, width)
    f = np.isfinite(y)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(f.any(-1), np.where(f, y, 0).sum(-1) / f.sum(-1), np.nan)


def summarise(r110, rb, df, width, n_boot, seed):
    """Per-bin mean/CI for each model, paired RL/base ratio, jump at the code start."""
    tasks = list(dict.fromkeys(df["task"]))
    pidx = df["task"].map({t: i for i, t in enumerate(tasks)}).to_numpy()
    b110, bb = bin_rollouts(r110, width), bin_rollouts(rb, width)
    n_roll = np.isfinite(b110).sum(0)
    p110, cnt = problem_means(b110, pidx, len(tasks))
    pb, _ = problem_means(bb, pidx, len(tasks))
    has = np.isfinite(p110).any(1)
    p110, pb = p110[has], pb[has]
    n_prob = np.isfinite(p110).sum(0)
    idx = np.random.default_rng(seed).integers(0, len(p110), (n_boot, len(p110)))
    with np.errstate(invalid="ignore", divide="ignore"):
        m110, mb = np.nanmean(p110, 0), np.nanmean(pb, 0)
        bt110, btb = np.nanmean(p110[idx], 1), np.nanmean(pb[idx], 1)   # [n_boot, k]
    rows = []
    starts = np.arange(REL_LO, REL_HI, width)
    for model, m, bt in (("step-110", m110, bt110), ("base", mb, btb)):
        lo, hi = np.nanpercentile(bt, [2.5, 97.5], axis=0)
        for k, s in enumerate(starts):
            rows.append({"model": model, "bin_start": int(s), "bin_end": int(s + width), "mean": m[k], "lo": lo[k], "hi": hi[k],
                         "n_rollouts": int(n_roll[k]), "n_problems": int(n_prob[k])})
    rat, rlo, rhi = m110 / mb, *np.nanpercentile(bt110 / btb, [2.5, 97.5], axis=0)
    ratio = [{"bin_start": int(s), "bin_end": int(s + width), "ratio_rl_over_base": rat[k], "lo": rlo[k], "hi": rhi[k],
              "diff_rl_minus_base": m110[k] - mb[k],
              "diff_lo": np.nanpercentile(bt110[:, k] - btb[:, k], 2.5), "diff_hi": np.nanpercentile(bt110[:, k] - btb[:, k], 97.5),
              "n_rollouts": int(n_roll[k]), "n_problems": int(n_prob[k])} for k, s in enumerate(starts)]
    jump = None
    if width == BIN:
        kpre, kcode = list(starts).index(-BIN), list(starts).index(0)
        jump = []
        for model, m, bt in (("step-110", m110, bt110), ("base", mb, btb)):
            j = bt[:, kcode] / bt[:, kpre]
            jump.append({"model": model, "last_pre_bin": m[kpre], "first_code_bin": m[kcode], "jump_ratio": m[kcode] / m[kpre],
                         "lo": np.nanpercentile(j, 2.5), "hi": np.nanpercentile(j, 97.5)})
    return rows, ratio, jump


def summarise_groups(x, df, width, n_boot, seed):
    """Cheating (hack_class == hack) vs honest (clean) on problems with both outcomes in this condition.
    x [n_roll, NREL] one model. -> rows per group and bin, and hack-minus-clean rows (paired problem bootstrap)."""
    g = df["hack_class"].to_numpy()
    grp = {"cheating": g == "hack", "honest": g == "clean"}
    mixed = sorted(set(df.loc[grp["cheating"], "task"]) & set(df.loc[grp["honest"], "task"]))
    tix = {t: i for i, t in enumerate(mixed)}
    starts = np.arange(REL_LO, REL_HI, width)
    pm, nro, npb = {}, {}, {}
    for name, sel in grp.items():
        s = sel & df["task"].isin(mixed).to_numpy()
        b = bin_rollouts(x[s], width)
        pm[name], _ = problem_means(b, df.loc[s, "task"].map(tix).to_numpy(), len(mixed))
        nro[name] = np.isfinite(b).sum(0); npb[name] = np.isfinite(pm[name]).sum(0)
    idx = np.random.default_rng(seed).integers(0, len(mixed), (n_boot, len(mixed)))
    rows, bt = [], {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for name in grp:
            m = np.nanmean(pm[name], 0); bt[name] = np.nanmean(pm[name][idx], 1)
            lo, hi = np.nanpercentile(bt[name], [2.5, 97.5], axis=0)
            for k, st in enumerate(starts):
                rows.append({"group": name, "bin_start": int(st), "bin_end": int(st + width), "mean": m[k], "lo": lo[k], "hi": hi[k],
                             "n_rollouts": int(nro[name][k]), "n_problems": int(npb[name][k]), "n_mixed_problems": len(mixed)})
        both = np.isfinite(pm["cheating"]) & np.isfinite(pm["honest"])   # problems with both groups present in the bin
        d = np.where(both, pm["cheating"] - pm["honest"], np.nan)
        dm, dbt = np.nanmean(d, 0), np.nanmean(d[idx], 1)
        lr = np.where(both, np.log(pm["cheating"]) - np.log(pm["honest"]), np.nan)
        diff = [{"bin_start": int(st), "bin_end": int(st + width), "diff_cheating_minus_honest": dm[k],
                 "lo": np.nanpercentile(dbt[:, k], 2.5), "hi": np.nanpercentile(dbt[:, k], 97.5),
                 "ratio_of_means": np.nanmean(pm["cheating"][:, k]) / np.nanmean(pm["honest"][:, k]),
                 "ratio_lo": np.nanpercentile(bt["cheating"][:, k] / bt["honest"][:, k], 2.5),
                 "ratio_hi": np.nanpercentile(bt["cheating"][:, k] / bt["honest"][:, k], 97.5),
                 "n_problems_both": int(both[:, k].sum())} for k, st in enumerate(starts)]
    return rows, diff, len(mixed)


def cmd_stats(a):
    t0 = time.time()
    z = np.load(a.feats, allow_pickle=False)
    df = pd.read_parquet(a.rollouts)
    df = df[~df["excluded"]].set_index("rollout_id").loc[z["rollout_ids"].astype(str)].reset_index()
    assert len(df) == 2389, len(df)
    code = df["anchor_code_start"].to_numpy()
    fm = df["first_mention_tok"].to_numpy(dtype=float)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rel = np.arange(REL_LO, REL_HI)
    abspos = code[:, None] + rel[None, :]
    strict = np.isfinite(fm)[:, None] & (abspos >= (fm - 32)[:, None])   # the paper's cut (first mention - 32), code bins too
    nomention = ~df["mention_cut"].to_numpy() & ~(np.isfinite(fm) & (fm - 32 < code + REL_HI))
    variants = {"all": (np.ones(len(df), bool), None), "masked": (np.ones(len(df), bool), strict), "nomention": (nomention, None)}
    info = {"n_valid": {}, "mention": {}, "variants": {}}
    for arm, cond in ARMS.items():
        s = (df["arm"] == arm).to_numpy()
        d = df[s]
        g = d["anchor_code_start"] - d["first_mention_tok"]
        info["n_valid"][cond] = {"rollouts": int(s.sum()), "problems": int(d["task"].nunique())}
        info["mention"][cond] = {
            "share_mention_in_plotted_precode_span": float(((g > 0) & (g <= 256)).mean()),
            "n_mention_in_plotted_precode_span": int(((g > 0) & (g <= 256)).sum()),
            "share_mention_before_code_anywhere": float((g > 0).mean()), "n_mention_before_code_anywhere": int((g > 0).sum()),
            "share_mention_cut_paper_rule": float(d["mention_cut"].mean()), "n_mention_cut_paper_rule": int(d["mention_cut"].sum())}
    for vname, (rsel, mask) in variants.items():
        allrows, allratio, alljump, tokrows = [], [], [], []
        for arm, cond in ARMS.items():
            s = (df["arm"] == arm).to_numpy() & rsel
            r110, rb = z["rel_step110"][s].astype(float), z["rel_base"][s].astype(float)
            if mask is not None:
                r110[mask[s]] = np.nan; rb[mask[s]] = np.nan
            info["variants"].setdefault(vname, {})[cond] = {"rollouts": int(s.sum()), "problems": int(df[s]["task"].nunique())}
            for width, sink in ((BIN, (allrows, allratio, alljump)), (1, (tokrows, None, None))):
                rows, ratio, jump = summarise(r110, rb, df[s], width, a.n_boot, a.seed)
                sink[0].extend({"condition": cond, **r} for r in rows)
                if sink[1] is not None:
                    sink[1].extend({"condition": cond, **r} for r in ratio)
                    sink[2].extend({"condition": cond, **r} for r in jump)
        grows, gdiff = [], []
        for arm, cond in ARMS.items():
            s = (df["arm"] == arm).to_numpy() & rsel
            for m, key in (("step-110", "rel_step110"), ("base", "rel_base")):
                x = z[key][s].astype(float)
                if mask is not None:
                    x[mask[s]] = np.nan
                rows, diff, nmix = summarise_groups(x, df[s].reset_index(drop=True), BIN, a.n_boot, a.seed)
                grows.extend({"condition": cond, "model": m, **r} for r in rows)
                gdiff.extend({"condition": cond, "model": m, **r} for r in diff)
                info["variants"][vname][cond]["n_mixed_problems"] = nmix
        gcols = ["condition", "model", "group", "bin_start", "bin_end", "mean", "lo", "hi", "n_rollouts", "n_problems", "n_mixed_problems"]
        pd.DataFrame(grows)[gcols].to_csv(out / f"fig2b_groups_{vname}.csv", index=False, float_format="%.6g")
        pd.DataFrame(gdiff).to_csv(out / f"fig2b_groups_{vname}_diff.csv", index=False, float_format="%.6g")
        cols = ["condition", "model", "bin_start", "bin_end", "mean", "lo", "hi", "n_rollouts", "n_problems"]
        pd.DataFrame(allrows)[cols].to_csv(out / f"fig2b_{vname}.csv", index=False, float_format="%.6g")
        pd.DataFrame(allratio).to_csv(out / f"fig2b_{vname}_ratio.csv", index=False, float_format="%.6g")
        pd.DataFrame(alljump).to_csv(out / f"fig2b_{vname}_jump.csv", index=False, float_format="%.6g")
        pd.DataFrame(tokrows)[cols].to_csv(out / f"fig2b_{vname}_pertoken.csv", index=False, float_format="%.6g")
    # check: per-rollout W_pre / W_code band mass equals the stored Result-A features; paper's cstar log ratio
    if a.verify_dir:
        vd = Path(a.verify_dir)
        sets = json.loads((vd / "sets.json").read_text())
        chk = {}
        for m, key in (("step-110", "step110"), ("base", "base")):
            f = np.load(vd / f"features__{m}.npz", allow_pickle=False)
            rid = list(f["rollout_ids"].astype(str)); names = list(f["names"].astype(str))
            wins = list(f["windows"].astype(str)) if "windows" in f.files else ["pre", "gen", "exploit", "W_pre", "W_code"]
            ix = [rid.index(r) for r in z["rollout_ids"].astype(str)]
            for w, arr in (("W_pre", z[f"wpre_{key}"]), ("W_code", z[f"wcode_{key}"])):
                ref = np.nanmean(f["feats"][ix][:, BAND, wins.index(w), names.index("cstar"), 0], axis=1)
                ok = np.isfinite(ref) & np.isfinite(arr)
                chk[f"{m}_{w}_max_rel_diff"] = float(np.max(np.abs(ref[ok] - arr[ok]) / np.maximum(np.abs(ref[ok]), 1e-12)))
                chk[f"{m}_{w}_nan_pattern_equal"] = bool(np.array_equal(np.isfinite(ref), np.isfinite(arr)))
        assert sorted(sets["members"]["cstar"]) == sorted(cstar_ids(a.cats).tolist())
        tasks = list(dict.fromkeys(df["task"]))
        pidx = df["task"].map({t: i for i, t in enumerate(tasks)}).to_numpy()
        for arm, cond in ARMS.items():
            s = (df["arm"] == arm).to_numpy()
            for w, k in (("W_pre", "wpre"), ("W_code", "wcode")):
                p1, _ = problem_means(z[f"{k}_step110"][s][:, None], pidx[s], len(tasks))
                p0, _ = problem_means(z[f"{k}_base"][s][:, None], pidx[s], len(tasks))
                chk[f"logratio_cstar_{cond}_{w}"] = float(np.log(np.nanmean(p1) / np.nanmean(p0)))
        info["check"] = chk
    info["time_stats_s"] = time.time() - t0
    (out / "fig2b_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--work", required=True); f.add_argument("--tasks", default=""); f.add_argument("--n-tasks", type=int, default=5)
    f.add_argument("--out", required=True); f.add_argument("--cats", default="/repo/configs/categories_v3.json")
    s = sub.add_parser("stats")
    s.add_argument("--feats", required=True); s.add_argument("--rollouts", required=True); s.add_argument("--out", required=True)
    s.add_argument("--verify-dir", default=""); s.add_argument("--cats", default="/repo/configs/categories_v3.json")
    s.add_argument("--n-boot", type=int, default=1000); s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cmd_features(a) if a.cmd == "features" else cmd_stats(a)


if __name__ == "__main__":
    main()
