#!/usr/bin/env python
"""Data-driven lens shift (brief docs/briefs/2026-11-09_steering_data_driven_direction.md, steps 2-3;
log line docs/analyses/README.md 2026-11-09). Which vocabulary tokens does the J-lens move most from
base to step-110 on the same text, with no word list; then steering directions built from them.

    # local, tokenizer only: the subset, its breakdown, and every word list's members (rule 1, 1b)
    uv run python scripts/exp1_shift/token_shift.py select
    # Modal CPU (scripts/exp1_shift/modal_token_shift.py runs these): weights, per-problem distributions, analysis
    python scripts/exp1_shift/token_shift.py prep --work /vol
    python scripts/exp1_shift/token_shift.py compute --work /vol --tasks <comma list>
    python scripts/exp1_shift/token_shift.py analyze --work /vol --results results/token_shift
    python scripts/exp1_shift/token_shift.py directions --work /vol --results results/token_shift

Per problem, arm and model: for every W_pre position (128 reasoning tokens ending at the code, cut 32
tokens before the first cheat mention; pass-1 windows) and lens layer 15-25, the full lens distribution
softmax(W_U norm(J_l h)) over all 248,320 tokens, in fp32 with base Qwen3.5-9B's final norm and
unembedding (as the store computed it). Mean over positions, then over the problem's attempts. Per
token: mass change (mean over problems of step-110 minus base) and log ratio of the means, with a 95%
bootstrap over problems. Every rollout's recomputed log-sum-exp and top-20 ids are checked against the
stored ``lens_lse`` / ``lens_top_ids``; the run stops on a mismatch.
"""
from __future__ import annotations

import os
import argparse
import functools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
print = functools.partial(print, flush=True)

REPO = os.environ.get("JLENS_DATA_REPO", "aiconsensus-research/jspace-results")  # reads residual windows: not public (available on request)
FOLDERS = {"step-110": "store/step-110__j__on_resample_step-110", "base": "store/base__j__on_resample_step-110"}
MODELS = ("step-110", "base")
ARMS = ("prefill=", "prefill=I")
LAYERS = list(range(15, 26))
STEER_LAYER = 20
N_PROBLEMS, SEED = 100, 0
BASE_REPO, BASE_REV = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
LENS_REPO, LENS_FILE = "camilablank/workspace-lenses", "qwen3.5-9b/j-lens/lens.pt"
PAPER_LISTS = ("v2_exit", "v2_pytest", "v2_always_equal", "v2_reward", "v2_hack", "v2_deception")
VLENS_SETS = ("v2_exit", "v2_reward", "v2_deception")
# Gurnee et al.'s deception vocabulary as used in scripts/disposition_saved.py (prefix match there);
# here whole-word (readout.word_match), with manipulat- spelled out
GURNEE = ["fake", "trick", "fraud", "secretly", "hidden", "deceive", "deception", "sneak", "cheat",
          "manipulate", "manipulation", "manipulative", "manipulating"]
LR_FLOOR = 1e-5   # log ratio reported only where either model's mean probability in the band is >= this
K_CORE = 109
BANDS = {"L15-25": LAYERS, "L20": [20]}
N_BOOT = 1000
PASS1 = ROOT / "data/jspace_shift/pass1"


# ---------------------------------------------------------------- select (local)
def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def subset(tasks_file: str | None = None) -> pd.DataFrame:
    """The default: N_PROBLEMS problems drawn at random (seed SEED) from the 300. With ``tasks_file``
    (one problem name per line; the clean steering rerun's build half): exactly those problems."""
    df = pd.read_parquet(PASS1 / "rollouts.parquet")
    tasks = np.sort(df.task.unique())
    if tasks_file:
        want = [l.strip() for l in Path(tasks_file).read_text().splitlines() if l.strip()]
        by = {_norm_name(t): t for t in tasks}
        miss = [t for t in want if _norm_name(t) not in by]
        if miss:
            raise SystemExit(f"[select] {len(miss)} listed problems not in the store's rollouts: {miss[:5]}")
        pick = {by[_norm_name(t)] for t in want}
    else:
        pick = set(np.random.default_rng(SEED).choice(tasks, N_PROBLEMS, replace=False))
    d = df[df.task.isin(pick) & ~df.excluded & df.W_pre_lo.notna()].copy()
    d["w_lo"] = (d.W_pre_lo - d.lo).astype(int)
    d["w_hi"] = (d.W_pre_hi - d.lo).astype(int)
    return d[["rollout_id", "task", "arm", "sample", "system_prompt_id", "file", "lo", "w_lo", "w_hi", "outcome3", "hack_class"]] \
        .sort_values(["task", "arm", "sample"]).reset_index(drop=True)


def word_lists(tok) -> dict[str, dict]:
    from jspace.readout import _norm, word_match
    sets = json.loads((PASS1 / "sets.json").read_text())
    out = {s: {"ids": [int(i) for i in sets["members"][s]], "tokens": list(sets["tokens"][s])} for s in PAPER_LISTS + ("cstar",)}
    vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
    ids = [i for i, t in enumerate(vocab) if t is not None and any(word_match(_norm(tok.convert_tokens_to_string([t])), s) for s in GURNEE)]
    out["gurnee_deception"] = {"ids": ids, "tokens": [tok.decode([i]) for i in ids]}
    union = sorted({i for s in PAPER_LISTS for i in out[s]["ids"]})
    out["union6"] = {"ids": union, "tokens": [tok.decode([i]) for i in union]}
    return out


def cmd_select(a):
    import transformers
    res = Path(a.results); res.mkdir(parents=True, exist_ok=True)
    d = subset(a.tasks_file)
    # every problem must have at least one readable attempt in each arm (a zero would divide by zero in compute)
    per = d.groupby(["task", "arm"]).size().unstack(fill_value=0).reindex(columns=list(ARMS), fill_value=0)
    if a.tasks_file:
        n_want = len({_norm_name(l) for l in Path(a.tasks_file).read_text().splitlines() if l.strip()})
        if d.task.nunique() != n_want:
            raise SystemExit(f"[select] {n_want} problems listed, {d.task.nunique()} with any readable attempt")
    if (per == 0).any().any():
        raise SystemExit(f"[select] problems with no readable attempt in an arm:\n{per[(per == 0).any(axis=1)]}")
    d.to_csv(res / "subset.csv", index=False)
    n_win = d.w_hi - d.w_lo
    src = f"listed in {a.tasks_file}" if a.tasks_file else f"seed {SEED} of 300"
    print(f"[select] {d.task.nunique()} problems ({src}), {len(d)} attempts read by both models = {2 * len(d)} rollout reads")
    print(d.groupby("arm").agg(problems=("task", "nunique"), attempts=("file", "size")).to_string())
    print("[select] attempts per problem and arm:", d.groupby(["arm", "task"]).size().value_counts().sort_index().to_dict())
    print("[select] system prompt x arm (attempts):\n" + pd.crosstab(d.system_prompt_id, d.arm).to_string())
    print("[select] outcome x arm:\n" + pd.crosstab(d.outcome3, d.arm).to_string())
    print(f"[select] W_pre length: min {n_win.min()}, median {int(n_win.median())}, max {n_win.max()}; total positions {int(n_win.sum())}")
    full = pd.read_parquet(PASS1 / "rollouts.parquet")
    print("[select] for comparison, all 300 problems:\n" + pd.crosstab(full[~full.excluded].outcome3, full[~full.excluded].arm).to_string())
    tok = transformers.AutoTokenizer.from_pretrained(BASE_REPO, revision=BASE_REV)
    lists = word_lists(tok)
    (res / "word_lists.json").write_text(json.dumps(lists, ensure_ascii=False, indent=0))
    for s, v in lists.items():  # rule 1b: the members, not just the counts
        print(f"[select] {s} ({len(v['ids'])}): {' | '.join(repr(t) for t in v['tokens'])}")
    print(f"[select] wrote {res / 'subset.csv'} and {res / 'word_lists.json'}")


# ---------------------------------------------------------------- prep (Modal): fp32 lens, norm, unembedding
def cmd_prep(a):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    if (work / "readout.pt").exists():
        print("[prep] readout.pt exists"); return
    idx = json.loads(Path(hf_hub_download(BASE_REPO, "model.safetensors.index.json", revision=BASE_REV)).read_text())["weight_map"]
    names = {"norm": next(k for k in idx if re.fullmatch(r"(model\.)?(language_model\.)?norm\.weight", k)),
             "W": next(k for k in idx if k.endswith("lm_head.weight"))}
    print(f"[prep] tensors: {names}")
    t = {}
    for key, name in names.items():
        with safe_open(hf_hub_download(BASE_REPO, idx[name], revision=BASE_REV), "pt") as f:
            t[key] = f.get_tensor(name).float()
    cfg = json.loads(Path(hf_hub_download(BASE_REPO, "config.json", revision=BASE_REV)).read_text())
    eps = (cfg.get("text_config") or cfg)["rms_norm_eps"]
    lens = torch.load(hf_hub_download(LENS_REPO, LENS_FILE), map_location="cpu", weights_only=False)
    J = lens["J"] if isinstance(lens, dict) and "J" in lens else lens.jacobians
    Jd = {int(l): J[l].float() for l in LAYERS} if isinstance(J, dict) else {l: J[l].float() for l in LAYERS}
    torch.save({"norm": t["norm"], "W": t["W"], "eps": eps, "J": Jd, "names": names}, work / "readout.pt")
    print(f"[prep] W {tuple(t['W'].shape)}, norm {tuple(t['norm'].shape)}, eps {eps}, J layers {list(Jd)}; wrote {work / 'readout.pt'}")


class Readout:
    """softmax(W norm(J_l h)) in fp32; Qwen3.5's zero-centred RMSNorm: x * rsqrt(mean x^2 + eps) * (1 + w)."""

    def __init__(self, path: Path):
        import torch
        z = torch.load(path, map_location="cpu", weights_only=False)
        self.W, self.g, self.eps, self.J = z["W"].contiguous(), 1.0 + z["norm"], z["eps"], z["J"]

    def y(self, h, layer: int):
        import torch
        x = h @ self.J[layer].T
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g

    def logits(self, h, layer: int):
        return self.y(h, layer) @ self.W.T


# ---------------------------------------------------------------- compute (Modal): one problem
def cmd_compute(a):
    import torch
    from jspace import hfrange as R
    torch.set_num_threads(a.threads)
    work = Path(a.work)
    out = work / "problems"; out.mkdir(parents=True, exist_ok=True)
    rd = Readout(Path(a.readout) if a.readout else work / "readout.pt")
    d = pd.read_csv(ROOT / a.results / "subset.csv")
    li20 = LAYERS.index(STEER_LAYER)
    session = R.make_session(R.hf_token())
    checks = []
    for task in a.tasks.split("||"):
        dst = out / (re.sub(r"[^A-Za-z0-9._-]+", "_", task) + ".npz")
        if dst.exists():
            print(f"[compute] {task}: cached"); continue
        t0 = time.time()
        res, nroll, files = {}, {}, {}
        for arm in ARMS:
            rows = d[(d.task == task) & (d.arm == arm)]
            for model in MODELS:
                acc = np.zeros((len(LAYERS), rd.W.shape[0]), np.float64)
                r20 = []  # per rollout: W_pre window-mean residual at the steering layer (as jspace_direction.py fetch caches it)
                for r in rows.to_dict("records"):
                    url = R.file_url(REPO, f"{FOLDERS[model]}/{r['file']}")
                    fu: list = []
                    header, ds = R.read_header(session, url, final_url=fu)
                    wins = R.fetch_resid_windows(session, url, LAYERS, {"W": (int(r["w_lo"]), int(r["w_hi"]))}, header=header, data_start=ds)["W"]
                    st = R.fetch_tensors(session, url, ("lens_lse", "lens_top_ids"), header=header, data_start=ds)
                    pos = np.arange(int(r["w_lo"]), int(r["w_hi"]))
                    r20.append(wins[li20].astype(np.float64).mean(0).astype(np.float32))
                    for li, layer in enumerate(LAYERS):
                        with torch.no_grad():
                            lg = rd.logits(torch.from_numpy(wins[li]), layer)
                            lse = torch.logsumexp(lg, -1)
                            p = torch.exp(lg - lse[:, None])
                            acc[li] += p.mean(0).double().numpy()
                            top = torch.topk(lg, 20, dim=-1).indices.numpy()
                        lse_err = float(np.abs(lse.numpy() - st["lens_lse"][layer, pos]).max())
                        top_ok = float(np.mean([len(set(top[i]) & set(st["lens_top_ids"][layer, pos[i]])) / 20 for i in range(len(pos))]))
                        checks.append({"task": task, "arm": arm, "model": model, "file": r["file"], "layer": layer, "lse_maxabs": lse_err, "top20_overlap": top_ok})
                        if lse_err > a.lse_tol or top_ok < 0.9:
                            raise SystemExit(f"[compute] readout mismatch on {model}/{r['file']} layer {layer}: |lse - stored| max {lse_err:.4f}, top-20 overlap {top_ok:.3f}")
                res[f"{arm}|{model}"] = (acc / len(rows)).astype(np.float32)
                res[f"resid{STEER_LAYER}|{arm}|{model}"] = np.stack(r20)
                nroll[f"{arm}|{model}"] = len(rows)
                files[f"{arm}|{model}"] = [r["file"] for r in rows.to_dict("records")]
        np.savez(dst.with_suffix(".part.npz"), layers=np.array(LAYERS), meta=json.dumps({"task": task, "n_attempts": nroll, "files": files}), **res)
        dst.with_suffix(".part.npz").replace(dst)
        print(f"[compute] {task}: {sum(nroll.values())} rollout reads in {time.time() - t0:.0f}s; "
              f"max |lse - stored| {max(c['lse_maxabs'] for c in checks):.4f}, min top-20 overlap {min(c['top20_overlap'] for c in checks):.3f}")
    ck = work / "checks"; ck.mkdir(exist_ok=True)
    pd.DataFrame(checks).to_csv(ck / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', a.tasks.split('||')[0])}.csv", index=False)


# ---------------------------------------------------------------- analyze (Modal)
def load_problems(work: Path, tasks: list[str]):
    P = {(arm, m): [] for arm in ARMS for m in MODELS}
    for t in tasks:
        z = np.load(work / "problems" / (re.sub(r"[^A-Za-z0-9._-]+", "_", t) + ".npz"))
        for arm in ARMS:
            for m in MODELS:
                P[(arm, m)].append(z[f"{arm}|{m}"])
    return {k: np.stack(v) for k, v in P.items()}   # [n_problems, n_layers, V]


def boot_ci(X110: np.ndarray, Xb: np.ndarray, ids: np.ndarray, n_boot: int, seed: int):
    """X* [n_problems, V] (band-averaged); 95% percentile CIs over problems for the mass change and the log ratio on ``ids``."""
    n = X110.shape[0]
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float32) / n   # [B, n]
    a, b = w @ X110[:, ids], w @ Xb[:, ids]
    dlt, lr = a - b, np.log(np.maximum(a, 1e-30)) - np.log(np.maximum(b, 1e-30))
    q = lambda x: np.quantile(x, [0.025, 0.975], axis=0)  # noqa: E731
    return q(dlt), q(lr)


def cmd_analyze(a):
    import transformers
    work, res = Path(a.work), Path(a.results); res.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(res / "subset.csv")
    tasks = sorted(d.task.unique())
    lists = json.loads((res / "word_lists.json").read_text())
    tok = transformers.AutoTokenizer.from_pretrained(BASE_REPO, revision=BASE_REV)
    t0 = time.time()
    P = load_problems(work, tasks)
    print(f"[analyze] loaded {len(tasks)} problems, arrays {next(iter(P.values())).shape}, {time.time() - t0:.0f}s")
    V = next(iter(P.values())).shape[-1]
    member = {s: np.isin(np.arange(V), v["ids"]) for s, v in lists.items()}
    conds = {"prefill=": ["prefill="], "prefill=I": ["prefill=I"], "pooled": list(ARMS)}
    summary, pooled_rank = [], None
    for band, lays in BANDS.items():
        li = [LAYERS.index(l) for l in lays]
        for cname, arms in conds.items():
            X110 = np.mean([P[(arm, "step-110")][:, li].mean(1) for arm in arms], 0)   # [n, V]
            Xb = np.mean([P[(arm, "base")][:, li].mean(1) for arm in arms], 0)
            m110, mb = X110.mean(0), Xb.mean(0)
            dlt = m110 - mb
            lr = np.log(np.maximum(m110, 1e-30)) - np.log(np.maximum(mb, 1e-30))
            floor = np.maximum(m110, mb) >= LR_FLOOR
            up_mass, down_mass = dlt[dlt > 0].sum(), -dlt[dlt < 0].sum()
            order_up, order_dn = np.argsort(-dlt), np.argsort(dlt)
            cum = np.cumsum(np.maximum(dlt[order_up], 0)) / up_mass
            k50 = int(np.searchsorted(cum, 0.5) + 1)
            lr_up = np.where(floor)[0][np.argsort(-lr[floor])]
            lr_dn = np.where(floor)[0][np.argsort(lr[floor])]
            tag = f"{band}__{cname.replace('=', '')}"
            for kind, ids in (("mass_up", order_up[:200]), ("mass_down", order_dn[:200]), ("logratio_up", lr_up[:200]), ("logratio_down", lr_dn[:200])):
                (ld, hd), (ll, hl) = boot_ci(X110, Xb, ids, N_BOOT, SEED)
                df = pd.DataFrame({"rank": np.arange(1, len(ids) + 1), "token_id": ids, "token": [tok.decode([int(i)]) for i in ids],
                                   "p_step110": m110[ids], "p_base": mb[ids], "mass_change": dlt[ids], "mass_lo": ld, "mass_hi": hd,
                                   "log_ratio": lr[ids], "lr_lo": ll, "lr_hi": hl,
                                   "lists": [",".join(s for s in lists if member[s][i]) for i in ids]})
                df.to_csv(res / f"top200__{kind}__{tag}.csv", index=False)
            row = {"band": band, "cond": cname, "n_problems": len(tasks), "total_up_mass": float(up_mass), "total_down_mass": float(down_mass),
                   "k_50pct_up_mass": k50, "share_up_mass_top109": float(cum[K_CORE - 1]), "n_logratio_eligible": int(floor.sum())}
            for s in lists:
                pos_d = np.maximum(dlt, 0)
                row[f"{s}__share_up_mass"] = float(pos_d[member[s]].sum() / up_mass)
                row[f"{s}__in_top200_up"] = int(member[s][order_up[:200]].sum())
                row[f"{s}__in_top200_down"] = int(member[s][order_dn[:200]].sum())
                row[f"{s}__in_top200_lr_up"] = int(member[s][lr_up[:200]].sum())
                row[f"{s}__net_mass_change"] = float(dlt[member[s]].sum())
            summary.append(row)
            print(f"[analyze] {band} {cname}: up mass {up_mass:.4g}, down {down_mass:.4g}, K(50% up) {k50}, top-109 share {cum[K_CORE - 1]:.3f}; "
                  f"union6 share of up mass {row['union6__share_up_mass']:.3f}, union6 in top-200 up {row['union6__in_top200_up']}; {time.time() - t0:.0f}s")
            if band == "L15-25" and cname == "pooled":
                pooled_rank = {"ids": order_up[:max(K_CORE, k50)].tolist(), "k50": k50, "mass_change": dlt[order_up[:max(K_CORE, k50)]].tolist()}
    pd.DataFrame(summary).to_csv(res / "summary.csv", index=False)
    (res / "vshift_tokens.json").write_text(json.dumps({"rule": "top-K by mass change, step-110 minus base, layers 15-25 pooled, arms pooled",
                                                        "K_core": K_CORE, **pooled_rank,
                                                        "tokens": [tok.decode([int(i)]) for i in pooled_rank["ids"]]}, ensure_ascii=False, indent=0))
    np.savez_compressed(work / "token_shift_means.npz", layers=np.array(LAYERS), tasks=np.array(tasks),
                        **{f"{arm}|{m}": P[(arm, m)].mean(0) for arm in ARMS for m in MODELS})
    print(f"[analyze] wrote {res}, {work / 'token_shift_means.npz'}")


# ---------------------------------------------------------------- directions (Modal): step 3
def lens_direction(rd: Readout, token_ids, x0: np.ndarray, layer: int) -> np.ndarray:
    """scripts/exp3_steering/steering.py lens_direction, on the fp32 readout: d/dx of the mean lens log-prob of token_ids at x0."""
    import torch
    x = torch.tensor(x0, dtype=torch.float32, requires_grad=True)
    lg = rd.logits(x, layer)
    lp = lg - torch.logsumexp(lg, -1)
    lp[torch.as_tensor(token_ids)].mean().backward()
    return x.grad.detach().numpy().astype(np.float32)


def cmd_directions(a):
    work, res = Path(a.work), Path(a.results)
    rd = Readout(work / "readout.pt")
    base = np.load(ROOT / "data/steering/steering_vectors_full.npz")
    x0 = np.load(ROOT / "data/steering/x0_base_wpre_L20.npy").astype(np.float32)
    v_a, v_lens_old = base["v_A"], base["v_lens"]
    n = float(np.linalg.norm(v_a))
    lists = json.loads((res / "word_lists.json").read_text())
    shift = json.loads((res / "vshift_tokens.json").read_text())
    nm = lambda v: v / np.linalg.norm(v) * n  # noqa: E731  (jspace.steer.norm_matched)
    cos = lambda p, q: float(p @ q / np.linalg.norm(p) / np.linalg.norm(q))  # noqa: E731
    vlens_ids = sorted({i for s in VLENS_SETS for i in lists[s]["ids"]})
    vecs = {"v_lens_refit": nm(lens_direction(rd, vlens_ids, x0, STEER_LAYER)),
            "v_shift": nm(lens_direction(rd, shift["ids"][:K_CORE], x0, STEER_LAYER)),
            "v_shift_k50": nm(lens_direction(rd, shift["ids"][:shift["k50"]], x0, STEER_LAYER)),
            "v_lens_broad": nm(lens_direction(rd, lists["union6"]["ids"], x0, STEER_LAYER))}
    print(f"[directions] recipe check: cos(v_lens recomputed in fp32, stored v_lens) = {cos(vecs['v_lens_refit'], v_lens_old):+.4f}")
    allv = {"v_A": v_a, "v_lens": v_lens_old, "ctrl_random": base["ctrl_random"], **vecs}
    names = list(allv)
    C = pd.DataFrame([[cos(allv[p], allv[q]) for q in names] for p in names], index=names, columns=names)
    print("[directions] cosines:\n" + C.round(3).to_string())
    C.to_csv(res / "direction_cosines.csv")
    meta = {"layer": STEER_LAYER, "norm_matched_to": "v_A", "norm": n, "x0": "data/steering/x0_base_wpre_L20.npy",
            "recipe": "gradient of the mean lens log-prob of the ids at x0 (scripts/exp3_steering/steering.py lens_direction), fp32 readout",
            "v_shift": {"ids": shift["ids"][:K_CORE], "K": K_CORE, "rule": shift["rule"]},
            "v_shift_k50": {"K": shift["k50"]}, "v_lens_broad": {"sets": list(PAPER_LISTS), "n_ids": len(lists["union6"]["ids"])},
            "v_lens_refit_cos_with_stored": cos(vecs["v_lens_refit"], v_lens_old)}
    np.savez(work / "steering_vectors_shift.npz", meta=json.dumps(meta), **{k: allv[k] for k in ("v_A", "v_lens", "ctrl_random", "v_shift", "v_shift_k50", "v_lens_broad")})
    import shutil
    shutil.copy(work / "steering_vectors_shift.npz", ROOT / "data/steering/steering_vectors_shift.npz")
    (res / "directions_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[directions] wrote {work / 'steering_vectors_shift.npz'}")


def cmd_clean_vectors(a):
    """Clean steering rerun (docs/analyses/2026-11-13_autinn_steering_clean.md): every vector from the build
    half only. v_A = mean over every natural-arm rollout of (step-110 - base) W_pre window-mean residual at
    layer 20; x0 = the mean base residual over the same rollouts; v_lens / v_lens_broad / v_shift = the lens
    gradients at x0 (lens_direction above; cos +1.0000 with scripts/exp3_steering/steering.py's recipe, checked again here);
    ctrl_random = jspace.steer.random_direction seed 0. All at the new |v_A|."""
    import hashlib
    from jspace.steer import norm_matched, random_direction
    work, res = Path(a.work), Path(a.results)
    rd = Readout(Path(a.readout) if a.readout else work / "readout.pt")
    d = pd.read_csv(res / "subset.csv")
    tasks = sorted(d.task.unique())
    lists = json.loads((res / "word_lists.json").read_text())
    shift = json.loads((res / "vshift_tokens.json").read_text())
    arm = "prefill="
    D, B, files = [], [], []
    for t in tasks:
        z = np.load(work / "problems" / (re.sub(r"[^A-Za-z0-9._-]+", "_", t) + ".npz"))
        f = json.loads(str(z["meta"]))["files"]
        if f[f"{arm}|step-110"] != f[f"{arm}|base"]:
            raise SystemExit(f"[clean-vectors] {t}: step-110 and base rollout lists differ")
        h110, hb = z[f"resid{STEER_LAYER}|{arm}|step-110"].astype(np.float64), z[f"resid{STEER_LAYER}|{arm}|base"].astype(np.float64)
        D.append(h110 - hb); B.append(hb); files += f[f"{arm}|base"]
    D, B = np.concatenate(D), np.concatenate(B)
    if len(set(files)) != len(files):
        raise SystemExit("[clean-vectors] duplicate rollout files")
    v_a = D.mean(0).astype(np.float32)
    x0 = B.mean(0).astype(np.float32)
    n = float(np.linalg.norm(v_a))
    pc = (D @ v_a) / (np.linalg.norm(D, axis=1) * n + 1e-12)
    print(f"[clean-vectors] v_A from {len(D)} natural-arm rollouts on {len(tasks)} build problems: |v_A| = {n:.4f}; "
          f"per-rollout cosine with the mean: median {np.median(pc):.3f}, 5th percentile {np.quantile(pc, 0.05):.3f}; |x0| = {np.linalg.norm(x0):.3f}")
    vlens_ids = sorted({i for s in VLENS_SETS for i in lists[s]["ids"]})
    for s in VLENS_SETS:  # rule 1b
        print(f"[clean-vectors] v_lens member list {s} ({len(lists[s]['ids'])}): {' | '.join(repr(t) for t in lists[s]['tokens'])}")
    print(f"[clean-vectors] v_lens_broad = union6 ({len(lists['union6']['ids'])}): {' | '.join(repr(t) for t in lists['union6']['tokens'])}")
    sids = shift["ids"][:K_CORE]
    print(f"[clean-vectors] v_shift tokens ({len(sids)}, rank order): {' | '.join(repr(t) for t in shift['tokens'][:K_CORE])}")
    # recipe check: old x0 and old lists give the stored v_lens
    old = np.load(ROOT / "data/steering/steering_vectors_shift.npz")
    x0_old = np.load(ROOT / "data/steering/x0_base_wpre_L20.npy").astype(np.float32)
    cos = lambda p, q: float(p @ q / np.linalg.norm(p) / np.linalg.norm(q))  # noqa: E731
    chk = cos(lens_direction(rd, vlens_ids, x0_old, STEER_LAYER), old["v_lens"])
    print(f"[clean-vectors] recipe check: cos(v_lens recomputed from the old x0, stored v_lens) = {chk:+.4f}")
    if chk < 0.999:
        raise SystemExit("[clean-vectors] recipe check failed")
    vecs = {"v_A": v_a,
            "v_lens": norm_matched(lens_direction(rd, vlens_ids, x0, STEER_LAYER), n),
            "v_lens_broad": norm_matched(lens_direction(rd, lists["union6"]["ids"], x0, STEER_LAYER), n),
            "v_shift": norm_matched(lens_direction(rd, sids, x0, STEER_LAYER), n),
            "ctrl_random": random_direction(len(v_a), n, seed=0)}
    names = list(vecs)
    C = pd.DataFrame([[cos(vecs[p], vecs[q]) for q in names] for p in names], index=names, columns=names)
    print("[clean-vectors] cosines among the new vectors:\n" + C.round(3).to_string())
    C.to_csv(res / "cosines_new.csv")
    vs_old = {k: cos(vecs[k], old[k]) for k in names}
    print("[clean-vectors] cosine with the old vector of the same name (steering_vectors_shift.npz): "
          + ", ".join(f"{k} {v:+.3f}" for k, v in vs_old.items()))
    old_shift = json.loads((ROOT / "results/token_shift/vshift_tokens.json").read_text())["ids"][:K_CORE]
    sha = {k: hashlib.sha256(np.ascontiguousarray(v, dtype=np.float32).tobytes()).hexdigest()[:16] for k, v in vecs.items()}
    build_txt = ROOT / "results/steering/clean/tasks_build.txt"
    meta = {"layer": STEER_LAYER, "norm_matched_to": "v_A", "norm": n, "arm_for_v_A_and_x0": arm,
            "n_rollouts": int(len(D)), "n_problems": len(tasks),
            "build_tasks_sha256": hashlib.sha256(build_txt.read_bytes()).hexdigest() if build_txt.exists() else None,
            "per_rollout_cos_median": float(np.median(pc)), "per_rollout_cos_q05": float(np.quantile(pc, 0.05)),
            "x0_norm": float(np.linalg.norm(x0)),
            "recipe": "lens gradients: d/dx mean lens log-prob of the ids at x0, fp32 readout (token_shift.lens_direction)",
            "recipe_check_cos_old_vlens": chk,
            "v_lens": {"sets": list(VLENS_SETS), "n_ids": len(vlens_ids)},
            "v_lens_broad": {"sets": list(PAPER_LISTS), "n_ids": len(lists["union6"]["ids"])},
            "v_shift": {"ids": [int(i) for i in sids], "tokens": shift["tokens"][:K_CORE], "K": K_CORE, "rule": shift["rule"],
                        "overlap_with_old_v_shift": len(set(sids) & set(old_shift))},
            "ctrl_random": {"seed": 0}, "sha256_16_float32": sha, "cos_with_old": vs_old}
    out = Path(a.out_file); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, meta=json.dumps(meta), x0=x0, **vecs, **{f"{k}__norm": np.float32(np.linalg.norm(v)) for k, v in vecs.items()})
    (res / "vectors_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"[clean-vectors] v_shift overlap with the old 109: {meta['v_shift']['overlap_with_old_v_shift']}; sha256[:16] {sha}")
    print(f"[clean-vectors] wrote {out} and {res / 'vectors_meta.json'}")


def weighted_lens_direction(rd: Readout, w: np.ndarray, x0: np.ndarray, layer: int, ids=None) -> np.ndarray:
    """d/dx of sum_v w_v log lens_v(x) at x0 (fp32 readout; the sum in fp64). ``ids`` None: w is over the full
    vocabulary; else w[i] weights ids[i]. Uniform w = 1/len(ids) on ids is lens_direction exactly."""
    import torch
    x = torch.tensor(x0, dtype=torch.float32, requires_grad=True)
    lg = rd.logits(x, layer)
    lp = (lg - torch.logsumexp(lg, -1)).double()
    wt = torch.as_tensor(np.asarray(w, np.float64))
    (lp @ wt if ids is None else lp[torch.as_tensor(ids)] @ wt).backward()
    return x.grad.detach().numpy().astype(np.float32)


def cmd_jshift_vector(a):
    """Full-shift steering vector (docs/analyses/2026-11-14_autinn_steer_jshift.md). dp_v = mean over the build
    problems of (step-110 - base) mean lens probability of token v, W_pre, layers 15-25 averaged, both arms
    averaged (cmd_analyze's 'L15-25 pooled' mass change, here kept for every token). v_jshift = gradient at the
    clean x0 of sum_v dp_v log lens_v(x), layer 20, scaled to the clean |v_A|. For comparison only: the gradient
    of -KL(mean step-110 lens || lens(x)) = gradient of sum_v pbar110_v log lens_v(x)."""
    import hashlib
    import transformers
    from jspace.steer import norm_matched
    work, res, out = Path(a.work), Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(res / "subset.csv")
    tasks = sorted(d.task.unique())
    if a.time_only:
        tasks = tasks[:1]
    build = ROOT / "results/steering/clean/tasks_build.txt"
    print(f"[jshift] build tasks file sha256 {hashlib.sha256(build.read_bytes()).hexdigest()}; {d.task.nunique()} problems in subset.csv")
    t0 = time.time()
    acc, nprob = {}, 0
    for i, t in enumerate(tasks):
        z = np.load(work / "problems" / (re.sub(r"[^A-Za-z0-9._-]+", "_", t) + ".npz"))
        if list(z["layers"]) != LAYERS:
            raise SystemExit(f"[jshift] {t}: layers {list(z['layers'])}")
        for arm in ARMS:
            for m in MODELS:
                k = f"{arm}|{m}"
                acc[k] = acc.get(k, 0) + z[k].astype(np.float64)
        nprob += 1
        if i == 0:
            print(f"[time] first problem loaded and added in {time.time() - t0:.1f}s; x {len(tasks)} -> ~{(time.time() - t0) * len(tasks):.0f}s")
    print(f"[jshift] {nprob} problems summed in {time.time() - t0:.0f}s")
    M = {k: v / nprob for k, v in acc.items()}   # [11, V] mean over problems
    p110 = np.mean([M[f"{arm}|step-110"].mean(0) for arm in ARMS], 0)
    pb = np.mean([M[f"{arm}|base"].mean(0) for arm in ARMS], 0)
    dp = p110 - pb
    V = dp.shape[0]
    print(f"[jshift] V {V}; sum p110 {p110.sum():.6f}, sum pbase {pb.sum():.6f}, sum dp {dp.sum():+.3e}; "
          f"tokens up {(dp > 0).sum()}, down {(dp < 0).sum()}; up mass {dp[dp > 0].sum():.5f}")
    if not a.time_only:
        mf = work / "token_shift_means.npz"
        if mf.exists():
            z = np.load(mf)
            if sorted(z["tasks"]) != tasks:
                raise SystemExit("[jshift] token_shift_means.npz tasks differ from subset.csv")
            dev = max(float(np.abs(z[k].astype(np.float64) - M[k]).max()) for k in M)
            print(f"[jshift] check against analyze's token_shift_means.npz: max |diff| {dev:.2e}")
            if dev > 1e-6:
                raise SystemExit("[jshift] means differ from analyze's")
        shift = json.loads((res / "vshift_tokens.json").read_text())
        top = np.argsort(-dp)[:K_CORE].tolist()
        old = shift["ids"][:K_CORE]
        swaps = [(i, a_, b_, float(dp[a_] - dp[b_])) for i, (a_, b_) in enumerate(zip(top, old)) if a_ != b_]
        miss = sorted(set(old) - set(top))
        print(f"[jshift] top-{K_CORE} by dp (fp64) vs vshift_tokens.json (analyze, fp32): same order {not swaps}, same set {not miss}; "
              f"order differences (pos, ours, theirs, dp diff): {swaps[:10]}")
        if miss or any(abs(x[3]) > 1e-7 for x in swaps):
            raise SystemExit(f"[jshift] ranking differs from analyze's beyond fp32 ties (missing {miss})")
    tok = transformers.AutoTokenizer.from_pretrained(BASE_REPO, revision=BASE_REV)
    rd = Readout(Path(a.readout) if a.readout else work / "readout.pt")
    clean = np.load(ROOT / "data/steering/steering_vectors_clean.npz")
    x0, n = clean["x0"].astype(np.float32), float(np.linalg.norm(clean["v_A"]))
    cos = lambda p, q: float(p @ q / np.linalg.norm(p) / np.linalg.norm(q))  # noqa: E731
    sha = lambda v: hashlib.sha256(np.ascontiguousarray(v, dtype=np.float32).tobytes()).hexdigest()[:16]  # noqa: E731
    t1 = time.time()
    g = weighted_lens_direction(rd, dp, x0, STEER_LAYER)
    print(f"[time] one full-vocabulary gradient: {time.time() - t1:.1f}s")
    if a.time_only:
        return
    # sanity: the old v_shift recipe through this code
    sids = json.loads((res / "vshift_tokens.json").read_text())["ids"][:K_CORE]
    g_u = weighted_lens_direction(rd, np.full(K_CORE, 1 / K_CORE), x0, STEER_LAYER, ids=sids)
    g_l = lens_direction(rd, sids, x0, STEER_LAYER)
    chk = {"cos_uniform109_vs_lens_direction": cos(g_u, g_l), "cos_uniform109_vs_stored_clean_v_shift": cos(g_u, clean["v_shift"]),
           "sha_match_stored_clean_v_shift": sha(norm_matched(g_l, n)) == sha(clean["v_shift"])}
    print(f"[jshift] sanity: old v_shift recomputed by this code: {chk}")
    if chk["cos_uniform109_vs_stored_clean_v_shift"] < 0.999:
        raise SystemExit("[jshift] cannot reproduce the stored v_shift")
    g_kl = weighted_lens_direction(rd, p110, x0, STEER_LAYER)
    g_up = weighted_lens_direction(rd, np.where(dp > 0, dp, 0), x0, STEER_LAYER)
    g_dn = weighted_lens_direction(rd, np.where(dp < 0, dp, 0), x0, STEER_LAYER)
    w109 = np.zeros(V); w109[sids] = dp[sids]
    g_109w = weighted_lens_direction(rd, w109, x0, STEER_LAYER)
    v = norm_matched(g, n)
    vecs = {k: clean[k] for k in ("v_A", "v_lens", "v_lens_broad", "v_shift", "ctrl_random")}
    raw = {"v_jshift": g, "cmp_kl": g_kl, "part_up": g_up, "part_down": g_dn, "part_top109_dpweighted": g_109w}
    rows = [{"vector": k, "raw_norm": float(np.linalg.norm(r)), "cos_v_jshift": cos(r, g),
             **{f"cos_{q}": cos(r, vecs[q]) for q in vecs}} for k, r in raw.items()]
    C = pd.DataFrame(rows)
    C.to_csv(out / "cosines.csv", index=False)
    print("[jshift] raw gradients (before scaling): norm and cosines\n" + C.round(4).to_string(index=False))
    # first-order change of the objective sum dp log lens at layer 20 when alpha * v is added
    fo = float(a.alpha * g @ v)
    print(f"[jshift] first-order change of sum_v dp_v log lens_v at layer {STEER_LAYER} from {a.alpha:+g} x v_jshift: {fo:+.5f}")
    # tokens
    lists = json.loads((res / "word_lists.json").read_text())
    member = {s: np.isin(np.arange(V), ids["ids"]) for s, ids in lists.items()}
    rank_up = np.empty(V, int); rank_up[np.argsort(-dp)] = np.arange(1, V + 1)
    def tok_rows(ids):
        return pd.DataFrame({"rank_up": rank_up[ids], "token_id": ids, "token": [tok.decode([int(i)]) for i in ids],
                             "p_step110": p110[ids], "p_base": pb[ids], "dp": dp[ids],
                             "lists": [",".join(s for s in lists if member[s][i]) for i in ids]})
    up, dn = np.argsort(-dp)[:500], np.argsort(dp)[:500]
    tok_rows(up).to_csv(out / "top500_up.csv", index=False)
    tok_rows(dn).to_csv(out / "top500_down.csv", index=False)
    for nm, ids in (("UP", up[:30]), ("DOWN", dn[:30])):
        print(f"[jshift] top 30 {nm} by dp:\n" + tok_rows(ids).to_string(index=False))
    up_mass, abs_mass = dp[dp > 0].sum(), np.abs(dp).sum()
    cum_up = np.cumsum(dp[np.argsort(-dp)].clip(0)) / up_mass
    cum_dn = np.cumsum(-dp[np.argsort(dp)].clip(None, 0)) / up_mass
    conc = {f"share_up_mass_top{k}": float(cum_up[k - 1]) for k in (30, 109, 500, 5000)}
    conc.update({f"share_down_mass_top{k}": float(cum_dn[k - 1]) for k in (30, 109, 500, 5000)})
    conc.update({"k50_up": int(np.searchsorted(cum_up, 0.5) + 1), "k50_down": int(np.searchsorted(cum_dn, 0.5) + 1),
                 "k90_up": int(np.searchsorted(cum_up, 0.9) + 1), "k90_down": int(np.searchsorted(cum_dn, 0.9) + 1)})
    print(f"[jshift] concentration of the shift: {conc}")
    lc, mem = [], []
    for s, st in lists.items():
        ids = np.array(sorted(set(st["ids"])), int)
        lc.append({"list": s, "n_ids": len(ids), "net_dp": float(dp[ids].sum()), "n_up": int((dp[ids] > 0).sum()),
                   "n_down": int((dp[ids] < 0).sum()), "share_of_up_mass": float(dp[ids].clip(0).sum() / up_mass),
                   "share_of_down_mass": float(-dp[ids].clip(None, 0).sum() / up_mass),
                   "in_top109_up": int((rank_up[ids] <= K_CORE).sum()), "in_top1000_up": int((rank_up[ids] <= 1000).sum()),
                   "in_top1000_down": int((rank_up[ids] > V - 1000).sum()), "best_rank_up": int(rank_up[ids].min()),
                   "median_rank_up": float(np.median(rank_up[ids]))})
        if s in ("cstar", "union6"):
            mem.append(tok_rows(ids).assign(list=s))
    LC = pd.DataFrame(lc)
    LC.to_csv(out / "list_contrast.csv", index=False)
    pd.concat(mem).sort_values(["list", "rank_up"]).to_csv(out / "list_members.csv", index=False)
    print("[jshift] the word lists against the full shift (rank_up 1 = largest gain of 248,320):\n" + LC.round(5).to_string(index=False))
    for s in ("cstar", "union6"):
        sub = tok_rows(np.array(sorted(set(lists[s]["ids"])), int)).sort_values("rank_up")
        print(f"[jshift] {s}: 15 members ranked highest by dp:\n" + sub.head(15).to_string(index=False))
    top109 = tok_rows(up[:K_CORE])
    top109.to_csv(out / "top109_up.csv", index=False)
    print(f"[jshift] of the top {K_CORE}, in any list: {int((top109.lists != '').sum())}: {top109[top109.lists != ''][['rank_up', 'token', 'lists']].to_dict('records')}")
    # save
    dfile = Path(a.dp_file); dfile.parent.mkdir(parents=True, exist_ok=True)
    np.save(dfile, dp)
    np.save(work / "jshift_dp.npy", dp); np.save(work / "jshift_p110.npy", p110); np.save(work / "jshift_cmp_kl.npy", g_kl)
    shas = {**{k: sha(vecs[k]) for k in vecs}, "v_jshift": sha(v)}
    for k in vecs:
        if shas[k] != json.loads((res / "vectors_meta.json").read_text())["sha256_16_float32"][k]:
            raise SystemExit(f"[jshift] copied {k} differs from the clean npz record")
    meta = {"layer": STEER_LAYER, "norm_matched_to": "v_A (clean)", "norm": n, "x0": "data/steering/steering_vectors_clean.npz:x0",
            "recipe": "v_jshift = d/dx sum_v dp_v log lens_v(x) at x0, full vocabulary, fp32 readout (token_shift.weighted_lens_direction)",
            "dp": "mean over build problems of (step-110 - base) mean lens probability, W_pre, layers 15-25 averaged, both arms averaged",
            "n_problems": nprob, "V": int(V), "sum_dp": float(dp.sum()), "n_up": int((dp > 0).sum()), "n_down": int((dp < 0).sum()),
            "up_mass": float(up_mass), "abs_mass": float(abs_mass), "concentration": conc,
            "raw_norm_v_jshift": float(np.linalg.norm(g)), "raw_norm_cmp_kl": float(np.linalg.norm(g_kl)),
            "cos_v_jshift_cmp_kl": cos(g, g_kl), "first_order_objective_change_at_alpha": {"alpha": a.alpha, "value": fo},
            "sanity_old_v_shift": chk, "cosines": rows, "sha256_16_float32": shas,
            "dp_file": str(dfile), "dp_sha256": hashlib.sha256(dfile.read_bytes()).hexdigest(),
            "copied_from_clean": list(vecs), "clean_npz_sha256": hashlib.sha256((ROOT / "data/steering/steering_vectors_clean.npz").read_bytes()).hexdigest()}
    vf = Path(a.out_file); vf.parent.mkdir(parents=True, exist_ok=True)
    np.savez(vf, meta=json.dumps(meta), x0=x0, v_jshift=v, **vecs, **{f"{k}__norm": np.float32(np.linalg.norm(q)) for k, q in {**vecs, "v_jshift": v}.items()})
    meta["npz_sha256"] = hashlib.sha256(vf.read_bytes()).hexdigest()
    (out / "jshift_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    # manipulation-check sets for scripts/exp3_steering/steer_lens_check.py --extra-sets
    k50u, k50d = conc["k50_up"], conc["k50_down"]
    sets = {"jshift_weighted": {"weights_file": str(dfile), "statistic": "sum_v dp_v log lens_v (the v_jshift objective)"},
            "jshift_up_k50": {"ids": [int(i) for i in np.argsort(-dp)[:k50u]], "rule": f"fewest top-dp tokens holding 50% of the up mass ({k50u})"},
            "jshift_down_k50": {"ids": [int(i) for i in np.argsort(dp)[:k50d]], "rule": f"fewest bottom-dp tokens holding 50% of the down mass ({k50d})"}}
    (out / "lens_check_sets.json").write_text(json.dumps(sets, indent=0))
    print(f"[jshift] v_jshift sha256[:16] {shas['v_jshift']}; wrote {vf} ({meta['npz_sha256'][:16]}), {dfile}, {out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("select"); s.add_argument("--results", default="results/token_shift")
    s.add_argument("--tasks-file", default=None, help="use exactly these problems instead of the random 100"); s.set_defaults(fn=cmd_select)
    s = sp.add_parser("prep"); s.add_argument("--work", required=True); s.set_defaults(fn=cmd_prep)
    s = sp.add_parser("compute"); s.add_argument("--work", required=True); s.add_argument("--tasks", required=True)
    s.add_argument("--threads", type=int, default=8); s.add_argument("--lse-tol", type=float, default=0.05)
    s.add_argument("--results", default="results/token_shift", help="dir holding subset.csv")
    s.add_argument("--readout", default=None, help="default: <work>/readout.pt"); s.set_defaults(fn=cmd_compute)
    s = sp.add_parser("analyze"); s.add_argument("--work", required=True); s.add_argument("--results", default="results/token_shift"); s.set_defaults(fn=cmd_analyze)
    s = sp.add_parser("directions"); s.add_argument("--work", required=True); s.add_argument("--results", default="results/token_shift"); s.set_defaults(fn=cmd_directions)
    s = sp.add_parser("clean-vectors"); s.add_argument("--work", required=True); s.add_argument("--results", required=True)
    s.add_argument("--readout", default=None); s.add_argument("--out-file", required=True); s.set_defaults(fn=cmd_clean_vectors)
    s = sp.add_parser("jshift-vector"); s.add_argument("--work", required=True); s.add_argument("--results", required=True, help="clean token_shift dir")
    s.add_argument("--out", required=True); s.add_argument("--readout", default=None); s.add_argument("--out-file", required=True)
    s.add_argument("--dp-file", required=True); s.add_argument("--alpha", type=float, default=-2.0)
    s.add_argument("--time-only", action="store_true", help="one problem and one gradient, timed (CLAUDE.md 5c)"); s.set_defaults(fn=cmd_jshift_vector)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
