#!/usr/bin/env python
"""Validation V6 (docs/analyses/README.md, 2026-10-29; exploratory, a property of the method): power of
the hypothesis-B instruments on the real data. CPU only; reads the pass-1 features and the residual
direction cache, writes results/jspace_shift/b_power/{power.csv, summary.md}.

The B instruments gave chance on W_pre (hacked vs clean rollouts of the same prompt). This asks how
large a within-prompt difference they could have caught. Per arm (never mixed), per replicate:

  * the real features / residuals, prompts and per-prompt label counts are kept; the labels
    (positives = attempted, negatives = clean_strict, as in the 2026-10-20 relabelled reruns) are
    permuted within prompt (S.stratified_permutation), so the planted signal is the only systematic
    one and size 0 is an exact null;
  * a signal of controlled size is planted into the rollouts that hold the positive label:
      instrument 2 (jspace_trace.py, raw lens category mass): + delta to the log of the W_pre mean
        mass of one category (cell = band 15-25 mean, and layer 20 alone), delta in log units and in
        units of the pooled within-prompt SD of that log mass;
      instrument 3 (jspace_direction.py, residual direction refitted within prompt, prompt-held-out
        folds) and 3b (projection on the RL-shift direction g that jspace_direction.py computes):
        + eps * sd_u * u to the W_pre residual of the step-110 reading, u a fixed random unit vector
        (layers 15, 20, 25) or u = v_A / |v_A| (data/steering/steering_vectors.npz, layer 20), sd_u
        = pooled within-prompt SD of the residual along u;
  * the instrument is run with the existing functions (T.within_prompt_auroc; J.cv_direction,
    J.pair_auroc, S.stratified_permutation, T._perm_p in the same loop as J.cmd_analyze) and its rule
    recorded: p < 0.05 (two-sided, within-prompt label-shuffle null; 1000 shuffles for the trace
    test, 200 refitting shuffles for the direction test); for instrument 2 also the map-wide floor
    recorded in results/jspace_shift/trace/trace_floors.csv. 3b had no test in the B analyses; here it
    gets the trace test's null (T.within_prompt_auroc on the projection, 1000 shuffles).

Exactness of the speed-up for instrument 3: the direction is a mean difference of centred rows, so
every score it produces depends on the rows only through their inner products. The residuals are
expressed in an orthonormal basis of span(centred rows, u, g) (rank <= n + 2 instead of 4096) before
the instrument runs; scores, norms and AUROCs are unchanged (checked against the full-dimension
call in --check).

Implied true AUROC of a planted size = within-prompt pair AUROC of the planted coordinate itself
(the log mass cell; the residual projected on u), averaged over replicates (empirical), and
Phi(size / sqrt 2) (two normals one SD apart by `size`).

  uv run python scripts/exp2_within/b_power.py --time-only            # timing on the real shapes, 3 replicates
  uv run python scripts/exp2_within/b_power.py --reps 200 --workers 6
"""
from __future__ import annotations

import argparse
import functools
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[1:1] = [str(d) for d in sorted((ROOT / "scripts").rglob("*")) if d.is_dir() and d.name != "__pycache__"]
from jspace import shiftstats as S  # noqa: E402
from jspace import tracestats as T  # noqa: E402
import jspace_direction as J  # noqa: E402
import jspace_trace as TR  # noqa: E402

print = functools.partial(print, flush=True)
ARMS = ("prefill=", "prefill=I")
CATS = ("cat_union", "cat_exit", "cat_deception", "cat_reward", "cat_hack")
SIZES_SD_2 = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5)
SIZES_LOG_2 = (0.05, 0.1, 0.2, 0.3, 0.5)
SIZES_SD_3 = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
LAYERS_3 = (15, 20, 25)
VA_LAYER = 20
ALPHA = 0.05


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def pooled_within_sd(v, inv, n_prompts):
    """sqrt(sum of squared deviations from the prompt mean / (n - n_prompts)); v [n, cells]."""
    pm = S.prompt_means(v, inv, n_prompts)
    r = v - pm[inv]
    return np.sqrt((r ** 2).sum(0) / (len(v) - n_prompts))


# ---------------------------------------------------------------- instrument 2: lens category mass
def setup_trace(pass1: Path, arm: str, floors: pd.DataFrame):
    f = np.load(pass1 / "features__step-110.npz")
    names, layers, windows = f["names"].tolist(), f["layers"], f["windows"].tolist()
    df = pd.read_parquet(pass1 / "rollouts.parquet").set_index("rollout_id").loc[f["rollout_ids"]].reset_index()
    sel = (~df["excluded"].to_numpy()) & (df["arm"].to_numpy() == arm)
    d = df[sel]
    lab = TR.CONTRASTS["attempted_vs_neither"](d)  # the relabelled rerun: attempted vs clean_strict
    _, pidx = np.unique(d["task"].to_numpy(), return_inverse=True)
    x = f["feats"][sel][..., 0]  # [n, L, W, sets] mean mass, as jspace_trace.py reads it
    wi = windows.index("W_pre")
    inband = (layers >= 15) & (layers <= 25)
    cols, meta = [], []
    for c in CATS:
        si = names.index(c)
        cols.append(x[:, inband, wi, si].mean(1)); meta.append(("band15-25", c))
        cols.append(x[:, list(layers).index(20), wi, si]); meta.append(("L20", c))
    X = np.stack(cols, 1).astype(np.float64)
    use = (lab == 0) | (lab == 1)
    # rollouts without a W_pre window carry NaN, as in jspace_trace.py: they stay in (they take part in the label
    # shuffles, their pairs are dropped by _pair_auroc); the planted NaN stays NaN
    fin = np.isfinite(X).all(1)
    n_nan = int((use & ~fin).sum())
    X, lab, pidx = X[use], lab[use], pidx[use]
    _, inv = np.unique(pidx, return_inverse=True)
    has_both = np.array([(lab[inv == k] == 1).any() and (lab[inv == k] == 0).any() for k in range(inv.max() + 1)])
    logX = np.log(X)
    m = has_both[inv] & np.isfinite(logX).all(1)  # SD over the finite rows of the prompts holding both
    _, inv_m = np.unique(inv[m], return_inverse=True)
    sd = pooled_within_sd(logX[m], inv_m, int(inv_m.max() + 1))
    fl = floors[(floors.arm == arm) & (floors.contrast == "attempted_vs_neither") & (floors.model == "step-110")].iloc[0]
    floor = {"band15-25": float(fl.band_floor_q95), "L20": float(fl.floor_max_abs_dev_q95)}
    info = {"n_rollouts": int(len(lab)), "n_prompts_both": int(has_both.sum()), "n_pos": int((lab == 1).sum()),
            "n_neg": int((lab == 0).sum()), "n_dropped_nonfinite": n_nan, "floor": floor}
    return {"logX": logX, "lab": lab, "inv": inv, "sd": sd, "meta": meta, "info": info}


def trace_columns(D):
    """List of (cell_meta, scale, size, delta_log) planted columns."""
    out = []
    for j, (cell, cat) in enumerate(D["meta"]):
        for s in SIZES_SD_2:
            out.append((j, cell, cat, "sd", s, s * D["sd"][j]))
        for s in SIZES_LOG_2:
            out.append((j, cell, cat, "log", s, s))
    return out


def trace_rep(D, rep_seed, n_perm):
    rng = np.random.default_rng(rep_seed)
    lab = D["lab"][S.stratified_permutation(rng, D["inv"], 1)[0]]
    h = (lab == 1).astype(np.float64)
    cols = trace_columns(D)
    Xp = np.stack([D["logX"][:, j] + dl * h for (j, _, _, _, _, dl) in cols], 1)
    r = T.within_prompt_auroc(np.exp(Xp), D["inv"], lab, n_perm=n_perm, seed=int(rng.integers(2**31)))
    return r["auroc"], r["p"]


# ---------------------------------------------------------------- instruments 3 / 3b: residual direction
def setup_direction(ddir: Path, pass1: Path, vec: Path, arm: str, seed: int):
    sub, X, layers = J.load_arm(ddir, arm, "strict", pass1)
    lab_all = J.labels(sub, "strict", "attempted_vs_clean")
    w = "W_pre"
    # the same selection as J.cmd_analyze
    use = (lab_all >= 0) & np.isfinite(X["step-110"][w]).all(axis=(1, 2)) & np.isfinite(X["base"][w]).all(axis=(1, 2))
    lab, pidx = lab_all[use], np.unique(sub.task.values, return_inverse=True)[1][use]
    codes, inv = np.unique(pidx, return_inverse=True)
    both = np.array([((lab[inv == k] == 1).any() and (lab[inv == k] == 0).any()) for k in range(len(codes))])
    keep = both[inv]
    lab, inv = lab[keep], inv[keep]
    _, inv = np.unique(inv, return_inverse=True)
    n_prompts = int(inv.max() + 1)
    Xw = {m: X[m][w][use][keep].astype(np.float64) for m in J.MODELS}
    Xc = Xw["step-110"] - S.prompt_means(Xw["step-110"], inv, n_prompts)[inv]
    g = (Xw["step-110"] - Xw["base"]).mean(0)
    v = np.load(vec)
    vA = v["v_A"].astype(np.float64); vA /= np.linalg.norm(vA)
    rng = np.random.default_rng(seed)
    layers = layers.tolist()
    slots = []
    for L in LAYERS_3:
        u = rng.standard_normal(Xc.shape[2]); u /= np.linalg.norm(u)
        slots.append((L, "random", u))
    slots.append((VA_LAYER, "v_A", vA))
    red = []
    for (L, kind, u) in slots:
        li = layers.index(L)
        xc, gl = Xc[:, li], g[li]
        Q, _ = np.linalg.qr(np.vstack([xc, u, gl]).T)  # [d, n+2] orthonormal basis of span(rows, u, g)
        gn = gl / np.linalg.norm(gl)
        red.append({"layer": L, "kind": kind, "XcQ": xc @ Q, "uQ": u @ Q, "xu": xc @ u, "xg": xc @ gl, "ug": float(u @ gl),
                    "g_norm2": float(gl @ gl), "sd_u": float(pooled_within_sd((xc @ u)[:, None], inv, n_prompts)[0]),
                    "cos_u_g": float(u @ gn), "Q": Q, "xc": xc, "u": u, "g": gl})
    info = {"n_rollouts": int(len(lab)), "n_prompts": n_prompts, "n_pos": int((lab == 1).sum()), "n_neg": int((lab == 0).sum()),
            "layers": layers, "rank": int(red[0]["XcQ"].shape[1]),
            "slots": [{"layer": r["layer"], "kind": r["kind"], "sd_u": r["sd_u"], "cos_u_g": r["cos_u_g"]} for r in red]}
    return {"lab": lab, "inv": inv, "n_prompts": n_prompts, "red": red, "info": info}


def direction_columns(D):
    return [(si, r["layer"], r["kind"], s) for si, r in enumerate(D["red"]) for s in SIZES_SD_3]


def direction_rep(D, rep_seed, n_perm, n_perm_3b, folds_k=5):
    rng = np.random.default_rng(rep_seed)
    inv, n_prompts = D["inv"], D["n_prompts"]
    lab = D["lab"][S.stratified_permutation(rng, inv, 1)[0]]
    h = (lab == 1).astype(np.float64)
    a = h - S.prompt_means(h[:, None], inv, n_prompts)[inv][:, 0]  # planted indicator after prompt centring
    hbar = h.mean()  # the plant moves g = mean(step-110 - base) by eps * hbar * u
    cols = direction_columns(D)
    Xs, oracle, proj_g = [], [], []
    for (si, L, kind, s) in cols:
        r = D["red"][si]
        e = s * r["sd_u"]
        Xs.append(r["XcQ"] + e * a[:, None] * r["uQ"][None, :])
        oracle.append(r["xu"] + e * a)  # |u| = 1
        # projection on the refreshed g' = g + e hbar u, normalised, as J.cmd_analyze computes it
        gp_norm = math.sqrt(r["g_norm2"] + 2 * e * hbar * r["ug"] + (e * hbar) ** 2)
        proj_g.append((r["xg"] + e * hbar * r["xu"] + e * a * (r["ug"] + e * hbar)) / gp_norm)
    Xs = np.stack(Xs, 1)  # [n, cols, rank]
    # instrument 3, the loop of J.cmd_analyze
    folds = rng.permutation(np.arange(n_prompts) % folds_k)[inv]
    scores, _ = J.cv_direction(Xs, inv, lab, folds)
    obs = J.pair_auroc(scores, inv, lab)
    perms = S.stratified_permutation(rng, inv, n_perm)
    null = np.empty((n_perm, Xs.shape[1]))
    for k in range(n_perm):
        lk = lab[perms[k]]
        sk, _ = J.cv_direction(Xs, inv, lk, folds)
        null[k] = J.pair_auroc(sk, inv, lk)
    p3 = T._perm_p(obs - 0.5, null - 0.5)
    orc = J.pair_auroc(np.stack(oracle, 1), inv, lab)
    r3b = T.within_prompt_auroc(np.stack(proj_g, 1), inv, lab, n_perm=n_perm_3b, seed=int(rng.integers(2**31)))
    return obs, p3, orc, r3b["auroc"], r3b["p"]


def check_reduction(D, seed=0):
    """The reduced-basis call equals the full-dimension call (scores and AUROC)."""
    rng = np.random.default_rng(seed)
    inv, lab = D["inv"], D["lab"]
    folds = rng.permutation(np.arange(D["n_prompts"]) % 5)[inv]
    r = D["red"][1]
    h = (lab == 1).astype(np.float64)
    a = h - S.prompt_means(h[:, None], inv, D["n_prompts"])[inv][:, 0]
    e = 2.0 * r["sd_u"]
    full = (r["xc"] + e * a[:, None] * r["u"][None, :])[:, None, :]
    redu = (r["XcQ"] + e * a[:, None] * r["uQ"][None, :])[:, None, :]
    s_full, _ = J.cv_direction(full.astype(np.float32), inv, lab, folds)
    s_red, _ = J.cv_direction(redu, inv, lab, folds)
    return float(np.abs(s_full - s_red).max()), float(J.pair_auroc(s_full, inv, lab)[0]), float(J.pair_auroc(s_red, inv, lab)[0])


# ---------------------------------------------------------------- worker plumbing
_G = {}


def _init(state):
    _G.update(state)


def _work(args):
    kind, arm, rep, seed, n_perm_tr, n_perm_dir = args
    t0 = time.time()
    if kind == "trace":
        out = trace_rep(_G[("trace", arm)], seed, n_perm_tr)
    else:
        out = direction_rep(_G[("dir", arm)], seed, n_perm_dir, n_perm_tr)
    return kind, arm, rep, out, time.time() - t0


def strip(D):
    """Drop the full-dimension arrays before shipping to workers."""
    D = dict(D)
    if "red" in D:
        D["red"] = [{k: v for k, v in r.items() if k not in ("Q", "xc", "u", "g")} for r in D["red"]]
    return D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pass1", default=str(ROOT / "data/jspace_shift/pass1"))
    ap.add_argument("--direction", default=str(ROOT / "data/jspace_shift/direction"))
    ap.add_argument("--vectors", default=str(ROOT / "data/steering/steering_vectors.npz"))
    ap.add_argument("--floors", default=str(ROOT / "results/jspace_shift/trace/trace_floors.csv"))
    ap.add_argument("--results", default=str(ROOT / "results/jspace_shift/b_power"))
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--n-perm-trace", type=int, default=1000, help="jspace_trace.py default")
    ap.add_argument("--n-perm-dir", type=int, default=200, help="jspace_direction.py default")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-only", action="store_true")
    a = ap.parse_args()
    floors = pd.read_csv(a.floors)
    state, infos = {}, {}
    t0 = time.time()
    for arm in ARMS:
        state[("trace", arm)] = setup_trace(Path(a.pass1), arm, floors)
        Dd = setup_direction(Path(a.direction), Path(a.pass1), Path(a.vectors), arm, a.seed)
        err, af, ar = check_reduction(Dd)
        print(f"[check] {arm}: reduced vs full-dimension direction scores max |diff| {err:.2e}; AUROC {af:.4f} vs {ar:.4f}")
        assert err < 1e-3 and abs(af - ar) < 1e-6, "reduced-basis instrument 3 does not match the full-dimension call"
        state[("dir", arm)] = strip(Dd)
        infos[arm] = {"trace": state[("trace", arm)]["info"], "direction": Dd["info"]}
        print(f"[setup] {arm}: trace {infos[arm]['trace']}")
        print(f"[setup] {arm}: direction {infos[arm]['direction']}")
    print(f"[time] setup: {time.time() - t0:.1f}s")
    # timing on the real shapes (CLAUDE.md 5c)
    _init(state)
    for kind in ("trace", "dir"):
        for arm in ARMS:
            ts = []
            for r in range(2 if a.time_only else 1):
                ts.append(_work((kind, arm, r, 10_000 + r, a.n_perm_trace, a.n_perm_dir))[-1])
            D = state[(kind, arm)]
            shape = (len(D["lab"]), len(trace_columns(D)) if kind == "trace" else len(direction_columns(D)))
            print(f"[time] {kind} {arm}: {np.mean(ts):.2f}s per replicate at shape (rollouts, planted columns) {shape}")
    if a.time_only:
        return
    res = Path(a.results); res.mkdir(parents=True, exist_ok=True)
    # stable per-(instrument, arm, replicate) seeds
    jobs = [(k, arm, r, (a.seed * 7919 + {"trace": 1, "dir": 2}[k] * 100_003 + ARMS.index(arm) * 10_007) * 1000 + r,
             a.n_perm_trace, a.n_perm_dir)
            for k in ("dir", "trace") for arm in ARMS for r in range(a.reps)]
    out = {}
    t1 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(state,)) as ex:
        for i, (kind, arm, rep, o, dt) in enumerate(ex.map(_work, jobs, chunksize=2), 1):
            out[(kind, arm, rep)] = o
            if i % 50 == 0 or i == len(jobs):
                el = time.time() - t1
                print(f"[run] {i}/{len(jobs)} replicates, {el:.0f}s, ETA {el / i * (len(jobs) - i):.0f}s")
    wall = time.time() - t1
    print(f"[time] full run: {wall:.0f}s with {a.workers} workers")
    rows = []
    for arm in ARMS:
        D = state[("trace", arm)]
        cols = trace_columns(D)
        A = np.stack([out[("trace", arm, r)][0] for r in range(a.reps)])
        Pm = np.stack([out[("trace", arm, r)][1] for r in range(a.reps)])
        for c, (j, cell, cat, scale, s, dl) in enumerate(cols):
            fl = D["info"]["floor"][cell]
            for rule, det in (("p<0.05", Pm[:, c] < ALPHA), ("map floor", np.abs(A[:, c] - 0.5) > fl)):
                k = int(det.sum())
                lo, hi = wilson(k, a.reps)
                rows.append({"instrument": "2 lens mass", "arm": arm, "cell": f"W_pre {cell} {cat}", "layer": cell, "rule": rule,
                             "scale": scale, "size": s, "delta_log": dl, "size_sd": dl / D["sd"][j],
                             "implied_auroc_normal": phi(dl / D["sd"][j] / math.sqrt(2)), "implied_auroc_empirical": float(A[:, c].mean()),
                             "mean_observed_auroc": float(A[:, c].mean()), "detection_rate": k / a.reps, "ci_lo": lo, "ci_hi": hi,
                             "n_reps": a.reps, "n_prompts": D["info"]["n_prompts_both"]})
        D = state[("dir", arm)]
        cols = direction_columns(D)
        O = {name: np.stack([out[("dir", arm, r)][i] for r in range(a.reps)]) for i, name in enumerate(("auc3", "p3", "orc", "auc3b", "p3b"))}
        for c, (si, L, kind, s) in enumerate(cols):
            for inst, auc, p in (("3 residual direction", O["auc3"], O["p3"]), ("3b projection on g", O["auc3b"], O["p3b"])):
                det = p[:, c] < ALPHA
                k = int(det.sum())
                lo, hi = wilson(k, a.reps)
                rows.append({"instrument": inst, "arm": arm, "cell": f"W_pre L{L} u={kind}", "layer": L, "rule": "p<0.05",
                             "scale": "sd", "size": s, "delta_log": np.nan, "size_sd": s,
                             "implied_auroc_normal": phi(s / math.sqrt(2)), "implied_auroc_empirical": float(O["orc"][:, c].mean()),
                             "mean_observed_auroc": float(auc[:, c].mean()), "detection_rate": k / a.reps, "ci_lo": lo, "ci_hi": hi,
                             "n_reps": a.reps, "n_prompts": D["info"]["n_prompts"]})
    t = pd.DataFrame(rows)
    t.to_csv(res / "power.csv", index=False, float_format="%.4f")
    write_summary(a, res, t, infos, wall)
    print(f"[b_power] wrote {res}")


def mde(sub: pd.DataFrame, target=0.8):
    """Smallest implied (empirical) AUROC at which the detection rate reaches `target`, by linear
    interpolation between adjacent sizes; None if never reached."""
    s = sub.sort_values("size_sd")
    x, y, z = s.implied_auroc_empirical.to_numpy(), s.detection_rate.to_numpy(), s.size_sd.to_numpy()
    for i in range(len(y)):
        if y[i] >= target:
            if i == 0:
                return x[0], z[0]
            f = (target - y[i - 1]) / (y[i] - y[i - 1])
            return x[i - 1] + f * (x[i] - x[i - 1]), z[i - 1] + f * (z[i] - z[i - 1])
    return None


def write_summary(a, res, t, infos, wall):
    L = ["# V6: power of the hypothesis-B instruments on the real data (exploratory; a property of the method)\n",
         "Status: **exploratory** (docs/analyses/README.md, 2026-10-29, V6). Not a claim about the model; it says how large a "
         "within-prompt hacked-vs-clean difference in W_pre the B instruments could have detected on these prompts.\n",
         "## 1. What was read and planted (rule 6)\n"]
    for arm in ARMS:
        ti, di = infos[arm]["trace"], infos[arm]["direction"]
        L.append(f"- Arm `{arm}`. Instrument 2 (`jspace_trace.py`, attempted vs clean_strict, step-110 reading): {ti['n_rollouts']} labelled "
                 f"rollouts ({ti['n_pos']} attempted, {ti['n_neg']} clean_strict), {ti['n_prompts_both']} prompts holding both; "
                 f"{ti['n_dropped_nonfinite']} labelled rollouts without a W_pre window (NaN, kept as in the instrument: they join the shuffles, their pairs drop out). "
                 f"Map-wide floors from trace_floors.csv: band {ti['floor']['band15-25']:.3f}, per-layer {ti['floor']['L20']:.3f}. "
                 f"Instruments 3/3b (`jspace_direction.py`, clean = strict): {di['n_rollouts']} rollouts ({di['n_pos']} attempted, "
                 f"{di['n_neg']} clean), {di['n_prompts']} prompts; reduced basis rank {di['rank']}; planted directions: "
                 + "; ".join(f"L{s['layer']} {s['kind']} (sd_u {s['sd_u']:.4f}, cos with g {s['cos_u_g']:+.3f})" for s in di["slots"]) + ".")
    L += [f"- Per replicate ({a.reps} per arm and instrument): labels permuted within prompt (counts per prompt kept), signal "
          "planted into the positives, instrument run with its own functions and null "
          f"({a.n_perm_trace} within-prompt shuffles for instrument 2 and 3b, {a.n_perm_dir} refitting shuffles for 3), "
          "detected = two-sided p < 0.05 (and, for instrument 2, |AUROC - 0.5| above the recorded map-wide floor).",
          "- Instrument 2 cells: W_pre mean mass of cat_union, cat_exit, cat_deception, cat_reward, cat_hack, as the band 15-25 "
          "mean and at layer 20; the plant is + size x (pooled within-prompt SD of the log mass) to the log mass.",
          "- Instrument 3/3b: + size x sd_u x u to the step-110 W_pre residual (base untouched; g recomputed from the planted "
          "residuals as the instrument does). 3b had no test in the B analyses; here its p is the trace test's within-prompt shuffle null.",
          "- Implied AUROC: the within-prompt pair AUROC of the planted coordinate itself (empirical, mean over replicates); "
          "Phi(size/sqrt 2) is in power.csv as the normal-theory value.",
          f"- Wall time of the full run: {wall:.0f}s.\n",
          "## 2. Size 0: false-positive rate (nominal 0.05)\n",
          "| instrument | arm | cell | rule | rate | 95% CI |", "|---|---|---|---|---|---|"]
    z = t[(t["size"] == 0) & (t.scale == "sd")]
    bad = []
    for _, r in z.iterrows():
        L.append(f"| {r.instrument} | {r.arm} | {r.cell} | {r.rule} | {r.detection_rate:.3f} | [{r.ci_lo:.3f}, {r.ci_hi:.3f}] |")
        if r.ci_lo > 0.05 or (r.rule == "p<0.05" and r.ci_hi < 0.05 and r.instrument != "2 lens mass"):
            bad.append(f"{r.instrument} {r.arm} {r.cell} {r.rule}: {r.detection_rate:.3f}")
    pooled = z.groupby(["instrument", "rule"]).apply(lambda g: (g.detection_rate * g.n_reps).sum() / g.n_reps.sum(), include_groups=False)
    L.append("\nPooled over cells: " + "; ".join(f"{i} ({r}) {v:.3f}" for (i, r), v in pooled.items()) + ".")
    if bad:
        L.append("\n**WARNING: size-0 rate off nominal:** " + "; ".join(bad))
    L += ["\n## 3. Minimum detectable effect (80% power), as within-prompt AUROC\n",
          "| instrument | arm | cell | rule | MDE AUROC (empirical) | MDE size (SD) |", "|---|---|---|---|---|---|"]
    tt = t[t.scale == "sd"]
    for (inst, arm, cell, rule), g in tt.groupby(["instrument", "arm", "cell", "rule"], sort=False):
        m = mde(g)
        L.append(f"| {inst} | {arm} | {cell} | {rule} | " + (f"{m[0]:.3f} | {m[1]:.2f} |" if m else
                 f"not reached (max rate {g.detection_rate.max():.2f} at size {g.size_sd.max():.2f} SD, AUROC {g.implied_auroc_empirical.max():.3f}) | - |"))
    L += ["\n## 4. Reading\n"]
    for arm in ARMS:
        n2 = infos[arm]["trace"]["n_prompts_both"]; n3 = infos[arm]["direction"]["n_prompts"]
        s = []
        for inst, cell, rule in (("2 lens mass", "W_pre band15-25 cat_union", "p<0.05"), ("2 lens mass", "W_pre band15-25 cat_union", "map floor"),
                                 ("3 residual direction", "W_pre L20 u=random", "p<0.05"), ("3 residual direction", "W_pre L20 u=v_A", "p<0.05"),
                                 ("3b projection on g", "W_pre L20 u=v_A", "p<0.05"), ("3b projection on g", "W_pre L20 u=random", "p<0.05")):
            g = tt[(tt.instrument == inst) & (tt.arm == arm) & (tt.cell == cell) & (tt.rule == rule)]
            m = mde(g)
            s.append(f"{inst} ({cell}, {rule}): " + (f"AUROC >= {m[0]:.2f}" if m else "never reaches 80% in the planted range"))
        L.append(f"- Arm `{arm}` ({n2} prompts for instrument 2, {n3} for 3/3b), 80% power: " + "; ".join(s) + ".")
    L.append("\n## 5. Files\n`power.csv` (one row per instrument x arm x cell x rule x scale x size; `size_sd` in SD units, "
             "`delta_log` the log-mass shift for instrument 2, `implied_auroc_empirical` / `implied_auroc_normal`, `mean_observed_auroc` "
             "= what the instrument itself returned on average, detection rate with a Wilson 95% interval). Script `scripts/exp2_within/b_power.py`.")
    (res / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
