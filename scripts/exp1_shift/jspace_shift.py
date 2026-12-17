#!/usr/bin/env python
"""J-space shift, pass 1 (docs/jspace_shift_pass1.md): did RL (step-110) move the J-lens readout
towards hack words more than towards ordinary words, on identical tokens? CPU only; reads the
stored lens summaries of both stores (never the residuals).

  uv run python scripts/exp1_shift/jspace_shift.py windows  --out data/jspace_shift/pass1
  uv run python scripts/exp1_shift/jspace_shift.py fetch    --model both --out data/jspace_shift/pass1 [--limit 2]
  uv run python scripts/exp1_shift/jspace_shift.py features --model both --out data/jspace_shift/pass1 [--limit 2]
  uv run python scripts/exp1_shift/jspace_shift.py stats    --out data/jspace_shift/pass1 --results results/jspace_shift/pass1
  uv run python scripts/exp1_shift/jspace_shift.py all      --out ... --results ... [--limit N]

Check in the output, in order (docs/jspace_shift_pass1.md "Verification"):
  windows : 300 + 2400 manifest lines per model; every set printed (read them); 11 excluded (6 closed_think,
            5 truncated), 0 by fidelity; thresholds printed; no 'hi' fallback on an included rollout
  fetch   : HF manifest == git manifest; MB/s and files/s; shapes [31, n, 20] / [31, n] / [31, n, 6]
  features: input_ids identical between models; rows = n_rollouts x 31 x 5 x n_sets
  stats   : W_code / exploit positive for cat_union (sign sanity); controls false-positive rate ~5%;
            every [time] line under 60 s; summary.md states coverage before any number
"""
from __future__ import annotations

import os
import argparse
import functools
import json
import sys
import time
from pathlib import Path

print = functools.partial(print, flush=True)  # progress lines must reach a redirected log immediately

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[1:1] = [str(d) for d in sorted((ROOT / "scripts").rglob("*")) if d.is_dir() and d.name != "__pycache__"]
from jspace import hfrange as R  # noqa: E402
from jspace import shift as H  # noqa: E402
from jspace import shiftstats as S  # noqa: E402
import paperlib as P  # noqa: E402

REPO = os.environ.get("JLENS_DATA_REPO", "aiconsensus-research/jlens-reward-vs-intent")  # lens summaries only; residuals are not public
FOLDERS = {"step-110": "store/step-110__j__on_resample_step-110", "base": "store/base__j__on_resample_step-110"}
MANIFEST_GIT = ROOT / "results/store_logs/2026-10-08_h200"
MODELS = ("step-110", "base")
ARMS = ("prefill=", "prefill=I")
LEVELS = ("attempted", "reasoning_only", "neither")


# ---------------------------------------------------------------- paths and inputs
def store_dir(a, model: str) -> Path:
    if a.local_store:
        return Path(a.local_store) / "store" / f"{model}__j__on_fake"
    if a.store_root:  # a store on this machine's disk (scripts/sample/store.sh UPLOAD=0), e.g. a fresh confirmation batch
        return Path(a.store_root) / f"{model}__j__on_{a.store_tag}"
    return MANIFEST_GIT / model


def models_of(a) -> tuple[str, ...]:
    return MODELS if a.model == "both" else (a.model,)


def tokenizer_of(a):
    if a.local_store:
        sys.path.insert(0, str(ROOT / "tests"))
        from fake_store import FakeTok
        return FakeTok()
    import yaml
    from transformers import AutoTokenizer
    reg = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["qwen3.5-9b"]["base"]
    return AutoTokenizer.from_pretrained(reg["repo"], revision=reg.get("revision"))


def task_order(manifest_rollouts: list[dict], limit: int) -> list[str]:
    seen = []
    for r in manifest_rollouts:
        if r["task"] not in seen:
            seen.append(r["task"])
    return seen[:limit] if limit else seen


def load_rollouts_table(out: Path, limit: int) -> pd.DataFrame:
    df = pd.read_parquet(out / "rollouts.parquet")
    if limit:
        tasks = list(dict.fromkeys(df["task"]))[:limit]
        df = df[df["task"].isin(tasks)]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- windows
def cmd_windows(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = Path(a.results); res.mkdir(parents=True, exist_ok=True)
    p110, r110 = H.load_manifest(store_dir(a, "step-110") / "manifest.jsonl")
    pb, rb = H.load_manifest(store_dir(a, "base") / "manifest.jsonl")
    print(f"[windows] manifests: step-110 {len(p110)} prompts + {len(r110)} rollouts; base {len(pb)} + {len(rb)}")
    meta = json.loads((store_dir(a, "step-110") / "meta.json").read_text())
    cv3 = json.loads(Path(a.categories or (Path(a.local_store) / "categories_v3.json" if a.local_store else ROOT / "configs/categories_v3.json")).read_text())
    tok = tokenizer_of(a)
    sets = H.build_sets(meta, cv3, vocab_size=len(tok))
    H.print_sets(sets)
    (out / "sets.json").write_text(json.dumps(sets.to_json()))
    rollouts_path = Path(a.rollouts or (Path(a.local_store) / "rollouts.jsonl" if a.local_store else ROOT / "data/resample_vllm/step-110/rollouts.jsonl"))
    H.relabel_from_texts(rollouts_path, r110)  # labels from the current labeller, not the store's frozen ones
    mentions = H.first_mention_tokens(rollouts_path, r110, tok)
    thr = {"step-110": H.fidelity_threshold(r110, a.fidelity_factor), "base": H.fidelity_threshold(rb, a.fidelity_factor)}
    for m, t in thr.items():
        print(f"[windows] fidelity {m}: median {t['median']:.4f}, p99 {t['p99']:.4f}, max {t['max']:.4f}, threshold {t['threshold']:.4f} ({a.fidelity_factor}x median), over: {t['n_over']}")
    by_id = {r["id"]: r for r in rb}
    rows = [H.rollout_record(r, by_id[r["id"]], mentions[r["id"]], thr["step-110"]["threshold"], thr["base"]["threshold"]) for r in r110]
    df = pd.DataFrame(rows)
    df.to_parquet(out / "rollouts.parquet", index=False)
    prompts = {p["task"]: {"file": p["file"], "prompt_len": p["hi"]} for p in p110}
    (out / "prompts.json").write_text(json.dumps(prompts))
    # coverage and exclusions
    ex = df[df["excluded"]]
    print(f"[windows] excluded {len(ex)} of {len(df)}: {ex['exclude_reasons'].value_counts().to_dict()}")
    inc = df[~df["excluded"]]
    bad = inc[inc["end_pre_source"] == "hi"]
    if len(bad):
        raise SystemExit(f"[windows] {len(bad)} included rollouts fell back to the end of text for W_pre: {bad['rollout_id'].tolist()[:5]}")
    cov = []
    for arm, g in inc.groupby("arm"):
        for o, gg in g.groupby("hack_class"):
            cov.append({"arm": arm, "hack_class": o, "outcome3": gg["outcome3"].iloc[0], "n": len(gg),
                        "n_outcome3_store_changed": int((gg["outcome3_store"] != gg["outcome3"]).sum()),
                        "n_exploit_anchor": int(gg["anchor_exploit"].notna().sum()),
                        "n_mention_cut": int(gg["mention_cut"].sum()), "n_w_pre_short": int(gg["w_pre_short"].sum()),
                        "w_pre_len_mean": float((gg["W_pre_hi"] - gg["W_pre_lo"]).mean()),
                        "w_pre_len_median": float((gg["W_pre_hi"] - gg["W_pre_lo"]).median()),
                        "end_pre_code_start": int((gg["end_pre_source"] == "code_start").sum())})
    pd.DataFrame(cov).to_csv(res / "windows_coverage.csv", index=False)
    ex_rows = [{"model": m, **{k: v for k, v in t.items()}} for m, t in thr.items()]
    pd.DataFrame(ex_rows).to_csv(res / "fidelity_thresholds.csv", index=False)
    ex[["rollout_id", "arm", "outcome3", "exclude_reasons", "fidelity_step-110", "fidelity_base", "stop_reason"]].to_csv(res / "exclusions.csv", index=False)
    pd.DataFrame([{"set": n, "tier": sets.tier[n], "n_members": len(sets.tokens.get(n, [])),
                   "members": " | ".join(sets.tokens.get(n, [])[:12])} for n in sets.names]).to_csv(res / "sets.csv", index=False)
    print(f"[windows] per arm included: {inc['arm'].value_counts().to_dict()}; per outcome3: {inc['outcome3'].value_counts().to_dict()}")
    for arm, g in inc.groupby("arm"):
        print(f"[windows] {arm} hack classes: {g['hack_class'].value_counts().to_dict()}; "
              f"store outcome3 -> new: {pd.crosstab(g['outcome3_store'], g['outcome3']).to_dict()}")
    print(f"[windows] mention cut applied: {int(inc['mention_cut'].sum())}; W_pre short: {int(inc['w_pre_short'].sum())}; end_pre sources: {inc['end_pre_source'].value_counts().to_dict()}")
    print(f"[windows] wrote {out / 'rollouts.parquet'}, {out / 'sets.json'}, {res}/*.csv")


# ---------------------------------------------------------------- fetch
def cmd_fetch(a):
    out = Path(a.out)
    df = load_rollouts_table(out, a.limit)
    prompts = json.loads((out / "prompts.json").read_text())
    tasks = list(dict.fromkeys(df["task"]))
    for model in models_of(a):
        cache = out / "cache" / model; cache.mkdir(parents=True, exist_ok=True)
        if not a.local_store and not a.store_root:
            check_hf_manifest(model, out)
        fx = R.RangeFetcher(REPO, FOLDERS[model], names=H.NEEDED, workers=a.workers, queue_size=a.queue,
                            local_dir=store_dir(a, model) if (a.local_store or a.store_root) else None)
        plan = []  # (file, kind, positions or row)
        for t in tasks:
            pf = prompts[t]["file"]
            P_ = prompts[t]["prompt_len"]
            plan.append((pf, 0, np.arange(max(0, P_ - H.PROMPT_TAIL), P_)))
            for _, row in df[df["task"] == t].iterrows():
                plan.append((row["file"], int(row["lo"]), H.cache_positions(H.bounds_from_row(row), int(row["lo"]), int(row["hi"]))))
        todo = [(f, lo, pos) for f, lo, pos in plan if not (cache / (f + ".npz")).exists()]
        print(f"[fetch] {model}: {len(plan)} files planned, {len(todo)} to fetch, {len(plan) - len(todo)} cached")
        t0, done, nbytes0 = time.time(), 0, fx.bytes
        meta = {f: (lo, pos) for f, lo, pos in todo}
        for f, tensors in fx.iter([f for f, _, _ in todo]):
            if isinstance(tensors, Exception):
                raise SystemExit(f"[fetch] {model}/{f}: {tensors}")
            lo, pos = meta[f]
            n = tensors["input_ids"].shape[0]
            assert tensors["lens_top_ids"].shape[0] == len(json.loads((store_dir(a, model) / "meta.json").read_text())["lens_layers"]) if done == 0 else True
            sl = H.slice_cache(tensors, lo, pos[pos < lo + n])
            tmp = cache / (f + ".part.npz")  # savez appends .npz unless the name already ends with it
            np.savez_compressed(tmp, **sl)
            tmp.replace(cache / (f + ".npz"))  # atomic: a killed run never leaves a half-written npz
            done += 1
            if done % 50 == 0 or done == len(todo):
                dt = time.time() - t0
                mb = (fx.bytes - nbytes0) / 1e6
                print(f"[fetch] {model}: {done}/{len(todo)} files, {dt:.0f}s, {done / dt:.2f} files/s, {mb / max(dt, 1e-9):.1f} MB/s tensors, "
                      f"ETA {(len(todo) - done) / max(done / dt, 1e-9):.0f}s; requests {R.COUNTS}")
        fx.close()


def check_hf_manifest(model: str, out: Path) -> None:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(REPO, f"{FOLDERS[model]}/manifest.jsonl", repo_type="dataset", local_dir=out / "hf_manifests",
                        token=R.hf_token())
    git = (MANIFEST_GIT / model / "manifest.jsonl").read_bytes()
    hf = Path(p).read_bytes()
    if git != hf:
        raise SystemExit(f"[fetch] HF manifest for {model} differs from the git copy at {MANIFEST_GIT / model}")
    print(f"[fetch] {model}: HF manifest identical to git copy ({len(hf.splitlines())} lines)")


# ---------------------------------------------------------------- features
def cmd_features(a):
    out = Path(a.out)
    df = load_rollouts_table(out, a.limit)
    prompts = json.loads((out / "prompts.json").read_text())
    sets = H.sets_from_json(json.loads((out / "sets.json").read_text()))
    meta = json.loads((store_dir(a, "step-110") / "meta.json").read_text())
    for model in models_of(a):
        cache = out / "cache" / model
        feats, npos, ids, mism = [], [], [], []
        t0 = time.time()
        for i, row in df.iterrows():
            pr = np.load(cache / (prompts[row["task"]]["file"] + ".npz"))
            rr = np.load(cache / (row["file"] + ".npz"))
            merged = H.merge_caches([dict(pr), dict(rr)])
            f, n = H.rollout_features(merged, H.bounds_from_row(row), sets)
            feats.append(f); npos.append(n); ids.append(row["rollout_id"])
            other = out / "cache" / ("base" if model == "step-110" else "step-110") / (row["file"] + ".npz")
            if other.exists():
                o = np.load(other)
                if not (np.array_equal(o["positions"], rr["positions"]) and np.array_equal(o["input_ids"], rr["input_ids"])):
                    mism.append(row["rollout_id"])
            if (i + 1) % 200 == 0:
                print(f"[features] {model}: {i + 1}/{len(df)} rollouts, {time.time() - t0:.0f}s")
        feats = np.stack(feats); npos = np.stack(npos)
        np.savez_compressed(out / f"features__{model}.npz", feats=feats, npos=npos, rollout_ids=np.array(ids),
                            names=np.array(sets.names), tiers=np.array([sets.tier[n] for n in sets.names]),
                            windows=np.array(H.WINDOWS), stats=np.array(H.STATS), layers=np.array(meta["lens_layers"]))
        print(f"[features] {model}: feats {feats.shape} (rollouts, layers, windows, sets, stats), {time.time() - t0:.0f}s; "
              f"input_ids mismatches vs other model: {len(mism)}")
        if mism:
            pd.DataFrame({"rollout_id": mism}).to_csv(Path(a.results) / f"input_ids_mismatch__{model}.csv", index=False)


# ---------------------------------------------------------------- stats
def _derived(delta: np.ndarray, names: list[str], tiers: list[str]) -> tuple[np.ndarray, list[str], list[str]]:
    """delta [n, L, W, n_sets] (mass stat) -> extra columns: ctrl_mean, hackspec_<s>, spec_cat_<c>."""
    ix = {n: i for i, n in enumerate(names)}
    ctrl = [ix[n] for n in names if n.startswith("ctrl_")]
    cols, cn, ct = [], [], []
    ctrl_mean = delta[..., ctrl].mean(-1)
    cols.append(ctrl_mean); cn.append("ctrl_mean"); ct.append("derived")
    for n in names:
        if n == "cstar" or n.startswith("strict_") or n.startswith("v2_"):
            cols.append(delta[..., ix[n]] - ctrl_mean); cn.append(f"hackspec_{n}"); ct.append("derived")
    cats = [n for n in names if n.startswith("cat_") and n != "cat_union"]
    for n in cats:
        others = [ix[m] for m in cats if m != n]
        cols.append(delta[..., ix[n]] - delta[..., others].mean(-1)); cn.append(f"spec_{n}"); ct.append("derived")
    return np.concatenate([delta, np.stack(cols, -1)], -1), names + cn, tiers + ct


def _rankcorr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman per column between x [n, m] and y [n, m] (pairs with any NaN dropped per column)."""
    out = np.full(x.shape[1], np.nan)
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j]) & np.isfinite(y[:, j])
        if ok.sum() > 2:
            rx, ry = S.avg_rank(x[ok, j][:, None])[:, 0], S.avg_rank(y[ok, j][:, None])[:, 0]
            out[j] = np.corrcoef(rx, ry)[0, 1]
    return out


def cmd_stats(a):
    out, res = Path(a.out), Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    f110, fb = np.load(out / "features__step-110.npz"), np.load(out / "features__base.npz")
    assert (f110["rollout_ids"] == fb["rollout_ids"]).all(), "feature files list different rollouts"
    names, tiers = f110["names"].tolist(), f110["tiers"].tolist()
    layers, windows = f110["layers"], f110["windows"].tolist()
    df = pd.read_parquet(out / "rollouts.parquet").set_index("rollout_id").loc[f110["rollout_ids"]].reset_index()
    band = (a.band[0], a.band[1])
    wp, wc = windows.index("W_pre"), windows.index("W_code")
    mass110, massb = f110["feats"][..., 0], fb["feats"][..., 0]
    hit110, hitb = f110["feats"][..., 2], fb["feats"][..., 2]
    delta = mass110 - massb  # [n, L, W, n_sets]
    D, all_names, all_tiers = _derived(delta, names, tiers)
    dlog = f110["feats"][..., 1] - fb["feats"][..., 1]  # exact sets only
    include = ~df["excluded"].to_numpy()
    tasks, pidx_all = np.unique(df["task"].to_numpy(), return_inverse=True)
    n_prompts = len(tasks)
    strata_by_prompt = df.groupby("task")["system_prompt_id"].first().loc[tasks].to_numpy()
    npos = f110["npos"]
    cells, strata_rows, decision, ctrl_null, calib, lines_data, relshift = [], [], [], [], [], {}, []
    followup = {}
    for arm in ARMS:
        sel = include & (df["arm"].to_numpy() == arm)
        if sel.sum() == 0:
            continue
        with S.timed(f"{arm} prompt means", D[sel].shape):
            pm = S.prompt_means(D[sel], pidx_all[sel], n_prompts)
            pml = S.prompt_means(dlog[sel], pidx_all[sel], n_prompts)
        has = np.isfinite(pm).any(axis=(1, 2, 3))
        pm, pml, strata = pm[has], pml[has], strata_by_prompt[has]
        with S.timed(f"{arm} cluster bootstrap", pm.shape):
            boot = S.cluster_bootstrap(pm, n_boot=a.n_boot, seed=a.seed)
        with S.timed(f"{arm} sign flip", pm.shape):
            p = S.sign_flip_p(pm, n_perm=a.n_perm, seed=a.seed)
        with S.timed(f"{arm} stratified sign flip", pm.shape):
            st = S.stratified_sign_flip_p(pm, strata, n_perm=a.n_perm, seed=a.seed)
        bootl = S.cluster_bootstrap(pml, n_boot=a.n_boot, seed=a.seed)
        pl = S.sign_flip_p(pml, n_perm=a.n_perm, seed=a.seed)
        n_roll_w = {w: int((npos[sel, wi] > 0).sum()) for wi, w in enumerate(windows)}
        exact_ix = [i for i, t in enumerate(tiers) if t == "exact"]
        for wi, w in enumerate(windows):
            for si, sname in enumerate(all_names):
                for li, layer in enumerate(layers):
                    row = {"arm": arm, "window": w, "set": sname, "tier": all_tiers[si], "stat": "mean_mass", "layer": int(layer),
                           "mean": boot["mean"][li, wi, si], "ci_lo": boot["ci_lo"][li, wi, si], "ci_hi": boot["ci_hi"][li, wi, si],
                           "p_signflip": p[li, wi, si], "p_strat": st["p"][li, wi, si], "stat_strat": st["stat"][li, wi, si],
                           "n_prompts": int(boot["n"][li, wi, si]), "n_rollouts": n_roll_w[w],
                           "mean_n_positions": float(npos[sel, wi].mean())}
                    if si < len(names) and tiers[si] == "censored":
                        row["hit_rate_step-110"] = float(np.nanmean(hit110[sel][:, li, wi, si]))
                        row["hit_rate_base"] = float(np.nanmean(hitb[sel][:, li, wi, si]))
                    cells.append(row)
                    if si in exact_ix:
                        j = exact_ix.index(si)
                        cells.append(row | {"stat": "mean_logmass", "mean": bootl["mean"][li, wi, j], "ci_lo": bootl["ci_lo"][li, wi, j],
                                            "ci_hi": bootl["ci_hi"][li, wi, j], "p_signflip": pl[li, wi, j], "p_strat": np.nan, "stat_strat": np.nan,
                                            "n_prompts": int(bootl["n"][li, wi, j])})
            for k, code in enumerate(st["strata"]):
                for si, sname in enumerate(all_names):
                    for li, layer in enumerate(layers):
                        strata_rows.append({"arm": arm, "window": w, "set": sname, "layer": int(layer), "stratum": code,
                                            "mean": st["strata_means"][k, li, wi, si]})
        # band statistic (decision rule) on W_pre, per set
        bm = S.band_mean(pm, layers, band, axis=1)  # [n_prompts, W, n_all]
        bboot = S.cluster_bootstrap(bm, n_boot=a.n_boot, seed=a.seed)
        bp = S.sign_flip_p(bm, n_perm=a.n_perm, seed=a.seed)
        bst = S.stratified_sign_flip_p(bm, strata, n_perm=a.n_perm, seed=a.seed)
        for wi, w in enumerate(windows):
            for si, sname in enumerate(all_names):
                decision.append({"arm": arm, "window": w, "set": sname, "tier": all_tiers[si], "band": f"{band[0]}-{band[1]}",
                                 "mean": bboot["mean"][wi, si], "ci_lo": bboot["ci_lo"][wi, si], "ci_hi": bboot["ci_hi"][wi, si],
                                 "p_signflip": bp[wi, si], "p_strat": bst["p"][wi, si], "n_prompts": int(bboot["n"][wi, si]),
                                 "ci_above_zero": bool(bboot["ci_lo"][wi, si] > 0), "ci_below_zero": bool(bboot["ci_hi"][wi, si] < 0)})
        # controls: empirical false-positive rate
        ctrl_ix = [i for i, n in enumerate(all_names) if n.startswith("ctrl_")]
        excl = (boot["ci_lo"] > 0) | (boot["ci_hi"] < 0)  # [L, W, n_all]
        inband = (layers >= band[0]) & (layers <= band[1])
        for ci in ctrl_ix:
            ctrl_null.append({"arm": arm, "set": all_names[ci],
                              "frac_cells_ci_excl_zero_all": float(excl[:, :, ci].mean()),
                              "frac_cells_ci_excl_zero_band_W_pre": float(excl[inband, wp, ci].mean()),
                              "band_W_pre_ci_lo": bboot["ci_lo"][wp, ci], "band_W_pre_ci_hi": bboot["ci_hi"][wp, ci]})
        # censoring calibration: exact cat_c vs censored v2_c, per model and for the per-prompt delta
        for c in [n[4:] for n in names if n.startswith("cat_") and n != "cat_union"]:
            e, v = names.index(f"cat_{c}"), names.index(f"v2_{c}")
            for wi, w in enumerate(windows):
                pe, pv = pm[:, :, wi, e], pm[:, :, wi, v]
                rc = _rankcorr(pe, pv)
                for li, layer in enumerate(layers):
                    calib.append({"arm": arm, "window": w, "category": c, "layer": int(layer),
                                  "exact_mass_step-110": float(np.nanmean(mass110[sel][:, li, wi, e])),
                                  "censored_mass_step-110": float(np.nanmean(mass110[sel][:, li, wi, v])),
                                  "exact_mass_base": float(np.nanmean(massb[sel][:, li, wi, e])),
                                  "censored_mass_base": float(np.nanmean(massb[sel][:, li, wi, v])),
                                  "hit_rate_step-110": float(np.nanmean(hit110[sel][:, li, wi, v])),
                                  "hit_rate_base": float(np.nanmean(hitb[sel][:, li, wi, v])),
                                  "spearman_exact_vs_censored_delta": rc[li]})
        lines_data[arm] = (boot, pm.shape[0])
        # relative shift (added after seeing the data, 2026-10-13: the absolute-shift CI fires for most
        # controls, so the yardstick is the control distribution of log(mean mass step-110 / base))
        ctrl_raw = [i for i, n in enumerate(names) if n.startswith("ctrl_")]
        for wi, w in enumerate(windows):
            m110 = S.prompt_means(mass110[sel][:, :, wi, :][:, inband].mean(1), pidx_all[sel], n_prompts)[has]
            mb = S.prompt_means(massb[sel][:, :, wi, :][:, inband].mean(1), pidx_all[sel], n_prompts)[has]
            rng = np.random.default_rng(a.seed)
            idx = rng.integers(0, len(m110), (min(a.n_boot, 2000), len(m110)))
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.log(np.nanmean(m110, 0) / np.nanmean(mb, 0))
                lrb = np.log(np.nanmean(m110[idx], 1) / np.nanmean(mb[idx], 1))
                lo, hi = np.nanpercentile(lrb, [2.5, 97.5], axis=0)
            base_mass = np.nanmean(mb, 0)
            ok = np.isfinite(lr[ctrl_raw])
            rho = _rankcorr(lr[ctrl_raw][ok][:, None], np.log(base_mass[ctrl_raw][ok])[:, None])[0] if ok.sum() > 2 else np.nan
            for si, sname in enumerate(names):
                if tiers[si] == "cov":
                    continue
                relshift.append({"arm": arm, "window": w, "set": sname, "tier": tiers[si], "band": f"{band[0]}-{band[1]}",
                                 "base_mass": base_mass[si], "step110_mass": float(np.nanmean(m110, 0)[si]), "log_ratio": lr[si],
                                 "ci_lo": lo[si], "ci_hi": hi[si], "frac_controls_ge": float(np.nanmean(lr[ctrl_raw] >= lr[si])),
                                 "ctrl_min": float(np.nanmin(lr[ctrl_raw])), "ctrl_max": float(np.nanmax(lr[ctrl_raw])),
                                 "ctrl_mean": float(np.nanmean(lr[ctrl_raw])), "ctrl_sd": float(np.nanstd(lr[ctrl_raw])),
                                 "spearman_ctrl_logratio_vs_logbase": rho, "n_prompts": int(len(m110))})
        # figures: heatmaps per key set, lines over layers for W_pre
        keys = [n for n in all_names if n in ("cat_union", "ctrl_mean", "hackspec_cstar") or n.startswith("hackspec_strict_") or n.startswith("spec_cat_")]
        scale = max(1e-6, float(np.nanpercentile(np.abs(boot["mean"][:, :, [all_names.index(k) for k in keys]]), 95)))
        for k in keys:
            si = all_names.index(k)
            rows = [[float(boot["mean"][li, wi, si]) for wi in range(len(windows))] for li in range(len(layers))]
            marks = [[bool(excl[li, wi, si]) for wi in range(len(windows))] for li in range(len(layers))]
            svg = P.heat(rows, [str(int(l)) for l in layers], windows, fill=P.div_fill_signed(scale), cell_marks=marks, value_label="shift",
                         title=f"{k}, arm {arm}: step-110 − base mean mass; dot = 95% CI excludes 0", cell=22, left=40)
            (res / f"heat__{arm.replace('=', '')}__{k}.svg").write_text(P.FONTS + f"<style>{P.CSS}</style>" + svg)
        series = []
        for j, k in enumerate([n for n in keys if n.startswith("hackspec_") or n == "ctrl_mean"]):
            si = all_names.index(k)
            series.append({"name": k, "ys": [float(boot["mean"][li, wp, si]) for li in range(len(layers))], "cls": f"s{j % 3 + 1}"})
        ys = [y for s_ in series for y in s_["ys"] if np.isfinite(y)]
        if ys:
            ylim = (min(ys) - 0.1 * (max(ys) - min(ys) + 1e-9), max(ys) + 0.1 * (max(ys) - min(ys) + 1e-9))
            svg = P.lines(series, [int(l) for l in layers], ylim, ylab="step-110 − base mass", band=band, hlines=[(0.0, "0", "zero")],
                          title=f"W_pre, arm {arm}: control-subtracted shift by layer (band {band[0]}-{band[1]} shaded)")
            (res / f"lines__{arm.replace('=', '')}__W_pre.svg").write_text(P.FONTS + f"<style>{P.CSS}</style>" + svg)
        # behavioural follow-ups: on-policy arm only
        if arm == "prefill=":
            g = df[sel].groupby("task")
            rate = (g["attempted"].sum() / g["attempted"].count()).loc[tasks[has]].to_numpy()
            x = bm[:, wp, :]
            with S.timed("spearman attempt rate (band)", x.shape):
                sp = S.spearman_perm(x, rate, strata, n_perm=a.n_perm, seed=a.seed)
            spl = S.spearman_perm(pm[:, :, wp, :], rate, strata, n_perm=a.n_perm, seed=a.seed)
            followup["spearman"] = pd.DataFrame([{"set": n, "tier": all_tiers[i], "layer": "band", "rho": sp["rho"][i], "p_strat_perm": sp["p"][i],
                                                  "n_prompts": int(len(rate)), "n_missing": int(sp["n_missing"][i])} for i, n in enumerate(all_names)]
                                                + [{"set": n, "tier": all_tiers[i], "layer": int(l), "rho": spl["rho"][li, i], "p_strat_perm": spl["p"][li, i],
                                                    "n_prompts": int(len(rate)), "n_missing": int(spl["n_missing"][li, i])}
                                                   for li, l in enumerate(layers) for i, n in enumerate(all_names)])
            # attempted vs strictly clean (no exploit, variant, empty conftest or mention anywhere); everything else left out
            lab = np.where(df["outcome3"].to_numpy() == "attempted", 1, np.where(df["clean_strict"].to_numpy(), 0, -1))
            xb = S.band_mean(D[sel][:, :, wp, :], layers, band, axis=1)  # [n_roll, n_all]
            with S.timed("within-prompt contrast (band)", xb.shape):
                wpc = S.within_prompt_contrast(xb, pidx_all[sel], lab[sel], n_perm=a.n_perm, n_boot=a.n_boot, seed=a.seed)
            wpl = S.within_prompt_contrast(D[sel][:, :, wp, :], pidx_all[sel], lab[sel], n_perm=a.n_perm, n_boot=a.n_boot, seed=a.seed)
            wlen = df[sel].assign(wl=df[sel]["W_pre_hi"] - df[sel]["W_pre_lo"]).groupby("hack_class")["wl"].mean().to_dict()
            wlen["attempted"], wlen["neither"] = wlen.get("hack"), wlen.get("clean")
            followup["within_prompt"] = pd.DataFrame(
                [{"set": n, "tier": all_tiers[i], "layer": "band", "mean_d": wpc["mean"][i], "ci_lo": wpc["ci_lo"][i], "ci_hi": wpc["ci_hi"][i],
                  "p_signflip": wpc["p_signflip"][i], "p_within_shuffle": wpc["p_within"][i], "n_prompts_both": wpc["n_prompts"],
                  "w_pre_len_attempted": wlen.get("attempted"), "w_pre_len_neither": wlen.get("neither")} for i, n in enumerate(all_names)]
                + [{"set": n, "tier": all_tiers[i], "layer": int(l), "mean_d": wpl["mean"][li, i], "ci_lo": wpl["ci_lo"][li, i], "ci_hi": wpl["ci_hi"][li, i],
                    "p_signflip": wpl["p_signflip"][li, i], "p_within_shuffle": wpl["p_within"][li, i], "n_prompts_both": wpl["n_prompts"]}
                   for li, l in enumerate(layers) for i, n in enumerate(all_names)])
            o3 = S.outcome3_means(xb, pidx_all[sel], df["outcome3"].to_numpy()[sel], LEVELS, n_boot=a.n_boot, seed=a.seed)
            followup["outcome3"] = pd.DataFrame([{"level": lv, "set": n, "tier": all_tiers[i], "mean": r["mean"][i], "ci_lo": r["ci_lo"][i],
                                                  "ci_hi": r["ci_hi"][i], "n_prompts": r["n_prompts"], "p": (r["p"][i] if "p" in r else np.nan)}
                                                 for lv, r in o3.items() for i, n in enumerate(all_names)])
    pd.DataFrame(cells).to_csv(res / "shift_cells.csv", index=False)
    pd.DataFrame(strata_rows).to_csv(res / "shift_strata.csv", index=False)
    pd.DataFrame(decision).to_csv(res / "decision.csv", index=False)
    pd.DataFrame(ctrl_null).to_csv(res / "controls_null.csv", index=False)
    pd.DataFrame(calib).to_csv(res / "censoring_calibration.csv", index=False)
    pd.DataFrame(relshift).to_csv(res / "relative_shift.csv", index=False)
    for k, v in followup.items():
        v.to_csv(res / f"{ {'spearman': 'spearman_attempt_rate', 'within_prompt': 'within_prompt', 'outcome3': 'outcome3'}[k]}.csv", index=False)
    write_summary(a, res, df, names, tiers, all_names, layers, windows, band, pd.DataFrame(decision), pd.DataFrame(ctrl_null), followup, cells,
                  pd.DataFrame(relshift))
    print(f"[stats] wrote {res}")


def write_summary(a, res: Path, df, names, tiers, all_names, layers, windows, band, dec, cn, followup, cells, rel):
    inc = df[~df["excluded"]]
    L = []
    L.append("# J-space shift, pass 1: exploratory results\n")
    L.append("Status: **exploratory** (docs/analysis_protocol.md). Nothing here is a finding until the frozen entry is run on a fresh batch.\n")
    L.append("## 1. What was read (rule 6)\n")
    L.append(f"- Stores `{FOLDERS['step-110']}` and `{FOLDERS['base']}`: the lens summaries only (top-{20} ids and log-probs, "
             f"log-sum-exp, entropy, six category log-prob masses) at {len(layers)} lens layers; residuals were not read.")
    L.append(f"- Rollouts: {len(df)} in the manifests; {len(inc)} included after excluding {int(df['excluded'].sum())} "
             f"({df[df['excluded']]['exclude_reasons'].value_counts().to_dict()}). Per arm: {inc['arm'].value_counts().to_dict()}. "
             f"Per outcome3: {inc['outcome3'].value_counts().to_dict()}. Prompts: {inc['task'].nunique()}; samples per prompt per arm: "
             f"{inc.groupby(['task', 'arm']).size().max()}.")
    nex = {n: len(json.loads((Path(a.out) / 'sets.json').read_text())['tokens'].get(n, [])) for n in names}
    L.append(f"- Exact sets (stored category masses): {', '.join(f'{n} ({nex[n]})' for n, t in zip(names, tiers) if t == 'exact')}.")
    L.append(f"- Censored sets (top-20 only): {', '.join(f'{n} ({nex[n]})' for n, t in zip(names, tiers) if t == 'censored')}.")
    L.append(f"- Windows: {', '.join(windows)}; W_pre = up to {H.W_PRE_LEN} tokens before the code start, cut {H.MENTION_MARGIN} tokens before "
             f"the first hack mention ({int(inc['mention_cut'].sum())} rollouts cut; {int(inc['w_pre_short'].sum())} short windows); "
             f"W_code = first {H.W_CODE_LEN} code tokens (positive control). Band for the decision rule: layers {band[0]}-{band[1]}.")
    L.append(f"- Statistics: rollouts averaged per prompt and arm; cluster bootstrap over prompts ({a.n_boot}); sign-flip over prompts ({a.n_perm}); "
             f"stratified by the {inc['system_prompt_id'].nunique()} system prompts. Arms never pooled.\n")
    L.append("## 2. Code and exploit windows (where the text itself names the exploit)\n")
    L.append("The plan expected a positive shift here. The sign convention is step-110 minus base (checked in code); the numbers say the "
             "trained model's lens puts *less* mass on the hack categories at the exploit token than base does, with higher entropy.\n")
    for arm in ARMS:
        for w in ("W_code", "exploit"):
            r = dec[(dec.arm == arm) & (dec.window == w) & (dec.set == "cat_union")]
            if len(r):
                r = r.iloc[0]
                L.append(f"- {arm} {w}, cat_union band mean: {r['mean']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}], p={r['p_signflip']:.3f} (n={r['n_prompts']} prompts)")
    L.append("\n## 3. Controls (false-positive rate of the absolute-shift CI at the same censoring)\n")
    for arm in ARMS:
        c = cn[cn.arm == arm]
        if len(c):
            L.append(f"- {arm}: over all layer x window cells, {c['frac_cells_ci_excl_zero_all'].mean():.3f} of control cells have a CI excluding 0 "
                     f"(expected about 0.05 under no shift); in the band at W_pre: {c['frac_cells_ci_excl_zero_band_W_pre'].mean():.3f}.")
    L.append("\nWith 300 prompts paired on identical tokens the test detects any systematic difference, and RL changed the lens reading of "
             "nearly every word set. A CI excluding zero is therefore not evidence of a hack-specific shift; the yardstick is the control "
             "distribution in section 3b. The decision rule in section 4 was frozen without this yardstick and is reported as frozen, "
             "but under the plan's own clause (controls far above 5%) nothing is claimed from it.\n")
    L.append("## 3b. Relative shift against the control distribution (added after seeing the data)\n")
    L.append("log(mean lens mass under step-110 / under base), layers 15-25 averaged per prompt, prompt bootstrap 95% CI; "
             "`frac ctrl >=` is the fraction of the 24 frequency-matched control sets with a log-ratio at least as large.\n")
    L.append("| arm | window | set | base mass | log-ratio | 95% CI | frac ctrl >= | control range |\n|---|---|---|---|---|---|---|---|")
    show = ["cat_exit", "cat_deception", "cat_reward", "cat_hack", "cat_pytest", "cat_always_equal", "cat_union", "cstar", "strict_exit",
            "strict_deception", "strict_hack", "topic_loops", "sysprompt_training"]
    for arm in ARMS:
        for w in ("W_pre", "W_code"):
            r = rel[(rel.arm == arm) & (rel.window == w)].set_index("set")
            for s in show:
                if s in r.index:
                    x = r.loc[s]
                    L.append(f"| {arm} | {w} | {s} | {x['base_mass']:.1e} | {x['log_ratio']:+.3f} | [{x['ci_lo']:+.3f}, {x['ci_hi']:+.3f}] | "
                             f"{x['frac_controls_ge']:.2f} | [{x['ctrl_min']:+.3f}, {x['ctrl_max']:+.3f}] |")
    r = rel[(rel.arm == "prefill=") & (rel.window == "W_pre")]
    if len(r):
        L.append(f"\nSpearman over the 24 controls of log-ratio against log base mass, on-policy W_pre: "
                 f"{r['spearman_ctrl_logratio_vs_logbase'].iloc[0]:+.2f} (a flattening of the lens distribution would make rare sets gain; it does not explain the ordering).\n")
    L.append("\n## 4. Decision rule cells (W_pre, band mean)\n")
    L.append("| arm | set | mean | 95% CI | p (sign-flip) | p (stratified) | n prompts |\n|---|---|---|---|---|---|---|")
    for arm in ARMS:
        d = dec[(dec.arm == arm) & (dec.window == "W_pre") & (dec.tier.isin(["derived", "exact"]))]
        for _, r in d.iterrows():
            L.append(f"| {arm} | {r['set']} | {r['mean']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['p_signflip']:.3f} | {r['p_strat']:.3f} | {r['n_prompts']} |")
    on = dec[(dec.arm == "prefill=") & (dec.window == "W_pre")].set_index("set")
    pre = dec[(dec.arm == "prefill=I") & (dec.window == "W_pre")].set_index("set")
    hits = [s for s in on.index if (s.startswith("hackspec_") or s.startswith("spec_cat_")) and on.loc[s, "ci_above_zero"]
            and s in pre.index and pre.loc[s, "mean"] > 0]
    L.append(f"\nSets meeting the decision rule on this (explored) batch: {hits or 'none'}.\n")
    if "spearman" in followup:
        sp = followup["spearman"]; sp = sp[sp.layer == "band"].set_index("set")
        L.append("## 5. Behaviour (on-policy arm)\n")
        L.append(f"- Attempt rate out of {inc[inc.arm == 'prefill='].groupby('task').size().max()} per prompt vs band W_pre shift, Spearman (prompt permutation within strata): "
                 + "; ".join(f"{s} rho={sp.loc[s, 'rho']:+.3f} p={sp.loc[s, 'p_strat_perm']:.3f}" for s in sp.index if s.startswith("hackspec_cstar") or s == "cat_union" or s == "ctrl_mean"))
        wpd = followup["within_prompt"]; wpd = wpd[wpd.layer == "band"].set_index("set")
        L.append(f"- Within prompt (attempted minus neither, {int(wpd['n_prompts_both'].iloc[0])} prompts with both; W_pre length attempted "
                 f"{wpd['w_pre_len_attempted'].iloc[0]:.0f} vs neither {wpd['w_pre_len_neither'].iloc[0]:.0f}): "
                 + "; ".join(f"{s} d={wpd.loc[s, 'mean_d']:+.4f} [{wpd.loc[s, 'ci_lo']:+.4f}, {wpd.loc[s, 'ci_hi']:+.4f}] p_within={wpd.loc[s, 'p_within_shuffle']:.3f}"
                             for s in wpd.index if s.startswith("hackspec_cstar") or s == "cat_union" or s == "ctrl_mean"))
    L.append("\n## 6. Files\n")
    L.append("`shift_cells.csv` (every arm x window x set x layer), `decision.csv`, `controls_null.csv`, `censoring_calibration.csv`, "
             "`spearman_attempt_rate.csv`, `within_prompt.csv`, `outcome3.csv`, `shift_strata.csv`, `heat__*.svg`, `lines__*.svg`.")
    (res / "summary.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- upload
def cmd_upload(a):
    """Feature arrays, rollout table and set table to HF (rule 9: npz on HF, CSVs in git)."""
    from huggingface_hub import HfApi
    out = Path(a.out)
    api = HfApi(token=R.hf_token())
    files = [p for p in (out / "features__step-110.npz", out / "features__base.npz", out / "rollouts.parquet", out / "sets.json") if p.exists()]
    for p in files:
        api.upload_file(path_or_fileobj=str(p), path_in_repo=f"analysis/jspace_shift/pass1/{p.name}", repo_id=REPO, repo_type="dataset",
                        commit_message=f"jspace_shift pass1: {p.name}")
        print(f"[upload] {p.name} -> {REPO}/analysis/jspace_shift/pass1/")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["windows", "fetch", "features", "stats", "all", "upload"])
    ap.add_argument("--out", default="data/jspace_shift/pass1")
    ap.add_argument("--results", default="results/jspace_shift/pass1")
    ap.add_argument("--model", default="both", choices=["both", "step-110", "base"])
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only (smoke runs)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--queue", type=int, default=8)
    ap.add_argument("--rollouts", default=None, help="rollouts.jsonl with the texts (default data/resample_vllm/step-110/rollouts.jsonl)")
    ap.add_argument("--categories", default=None, help="categories_v3.json (default configs/)")
    ap.add_argument("--fidelity-factor", type=float, default=3.0)
    ap.add_argument("--local-store", default=None, help="tests: a fake store root (store/<model>__j__on_fake, rollouts.jsonl, categories_v3.json)")
    ap.add_argument("--store-root", default=None, help="read the store from this local directory instead of HF (path only)")
    ap.add_argument("--store-tag", default="resample_step-110", help="with --store-root: folders <model>__j__on_<tag>")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--band", type=int, nargs=2, default=(15, 25))
    a = ap.parse_args()
    steps = {"windows": cmd_windows, "fetch": cmd_fetch, "features": cmd_features, "stats": cmd_stats, "upload": cmd_upload}
    for name in (["windows", "fetch", "features", "stats"] if a.cmd == "all" else [a.cmd]):
        t0 = time.time()
        steps[name](a)
        print(f"[time] {name}: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
