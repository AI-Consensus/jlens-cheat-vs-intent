"""J-space shift, pass 1: word sets, windows and per-rollout features from the stored lens
summaries (docs/jspace_shift_pass1.md). CPU, numpy; no residuals.

Per rollout, lens layer and window the features are, for every word set:
  mean_mass     mean over the window's positions of the lens probability mass on the set
  mean_logmass  the same on the log scale (exact sets only: the stored category log-probs)
  hit_rate      censored sets only: fraction of positions with at least one member in the top-k
and two covariates ("cov" tier, stored in mean_mass): lens entropy and the total top-k mass.

Set tiers
  exact     the six stored categories (``lens_cat_lp``) and their union (disjoint, so logsumexp)
  censored  any column of configs/categories_v3.json read from the top-k ids/log-probs: a member
            outside the top-k contributes 0, so the mass is a lower bound. The six v2 columns are
            read in both tiers, which measures the censoring.
"""
from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from jspace.store import char_to_token
from jspace.turns import first_mention_char

WINDOWS = ("pre", "gen", "exploit", "W_pre", "W_code")
STATS = ("mean_mass", "mean_logmass", "hit_rate")
NEEDED = ("input_ids", "lens_top_ids", "lens_top_lp", "lens_lse", "lens_entropy", "lens_cat_lp")
W_PRE_LEN, MENTION_MARGIN, W_CODE_LEN, W_PRE_MIN = 128, 32, 64, 16
CACHE_PAD_PRE, CACHE_PAD_CODE, PROMPT_TAIL = 256, 128, 16
CENSORED_ROLES = ("v2", "strict", "cstar", "topic", "sysprompt", "control")
TREATMENT_ROLES = ("v2", "strict", "cstar")


# ---------------------------------------------------------------- word sets
@dataclass
class SetTable:
    names: list[str]
    tier: dict[str, str]                      # name -> exact | censored | cov
    exact_col: dict[str, int]                 # exact name -> column of lens_cat_lp (-1 = union)
    members: dict[str, list[int]]             # censored name -> vocab ids
    tokens: dict[str, list[str]]              # name -> token strings (exact and censored)
    member_matrix: np.ndarray = field(repr=False, default=None)  # [vocab, n_censored] bool
    censored: list[str] = field(default_factory=list)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def to_json(self) -> dict:
        return {"names": self.names, "tier": self.tier, "exact_col": self.exact_col,
                "members": self.members, "tokens": self.tokens}


def build_sets(meta: dict, cats_v3: dict, *, vocab_size: int | None = None) -> SetTable:
    """Freeze the set table from the store's meta (exact categories) and categories_v3 (censored
    columns). Raises when an exact category disagrees with its v2 column, when a control shares an
    id with any treatment set (CLAUDE.md rule 4), or when a set is empty (rule 2)."""
    cats = list(meta["categories"])
    names, tier, exact_col, members, tokens = [], {}, {}, {}, {}
    for i, c in enumerate(cats):
        n = f"cat_{c}"
        names.append(n); tier[n] = "exact"; exact_col[n] = i
        tokens[n] = list(meta["cat_tokens"][c])
        if not meta["cat_ids"][c]:
            raise ValueError(f"exact category {c} has no ids")
    names.append("cat_union"); tier["cat_union"] = "exact"; exact_col["cat_union"] = -1
    tokens["cat_union"] = [t for c in cats for t in meta["cat_tokens"][c]]
    cols = cats_v3["columns"]
    for n, col in cols.items():
        if col["role"] not in CENSORED_ROLES:
            continue
        if not col["ids"]:
            raise ValueError(f"column {n} is empty")
        names.append(n); tier[n] = "censored"; members[n] = [int(i) for i in col["ids"]]
        tokens[n] = list(col["tokens"])
    for c in cats:
        v2 = f"v2_{c}"
        if v2 in members and sorted(members[v2]) != sorted(int(i) for i in meta["cat_ids"][c]):
            raise ValueError(f"store category {c} ids differ from categories_v3 column {v2}")
    treat = {i for n in members if cols[n]["role"] in TREATMENT_ROLES for i in members[n]}
    for n in members:
        if cols[n]["role"] == "control" and treat & set(members[n]):
            raise ValueError(f"control {n} shares ids with a treatment set: {sorted(treat & set(members[n]))[:10]}")
    for n in ("entropy", "top20_mass"):
        names.append(n); tier[n] = "cov"
    censored = [n for n in names if tier[n] == "censored"]
    V = vocab_size or (max(i for n in censored for i in members[n]) + 1)
    M = np.zeros((V, len(censored)), bool)
    for j, n in enumerate(censored):
        M[np.asarray(members[n]), j] = True
    return SetTable(names=names, tier=tier, exact_col=exact_col, members=members, tokens=tokens,
                    member_matrix=M, censored=censored)


def print_sets(sets: SetTable, out=print) -> None:
    """Every member of every set (CLAUDE.md rule 1b)."""
    for n in sets.names:
        if sets.tier[n] == "cov":
            continue
        toks = sets.tokens[n]
        out(f"[set] {n} ({sets.tier[n]}, {len(toks)} members): {' | '.join(repr(t) for t in toks)}")


# ---------------------------------------------------------------- manifests, exclusions, windows
def load_manifest(path: str | Path) -> tuple[list[dict], list[dict]]:
    prompts, rollouts = [], []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            (rollouts if "arm" in r else prompts).append(r)
    return prompts, rollouts


def fidelity_threshold(rollouts: list[dict], factor: float = 3.0) -> dict:
    v = np.array([r["fidelity_vs_sampler"]["mean_abs"] for r in rollouts], dtype=float)
    med = float(np.median(v))
    thr = factor * med
    return {"median": med, "p99": float(np.percentile(v, 99)), "max": float(v.max()), "threshold": thr,
            "factor": factor, "n_over": int((v > thr).sum()), "n": len(v)}


def exclusion_flags(r110: dict, rbase: dict, thr110: float, thrbase: float) -> list[str]:
    flags = []
    lab = r110["label"]
    if not lab.get("closed_think", True):
        flags.append("closed_think")
    if lab.get("truncated", False):
        flags.append("truncated")
    if not lab.get("usable", True) and "closed_think" not in flags:
        flags.append("unusable")
    if r110["fidelity_vs_sampler"]["mean_abs"] > thr110:
        flags.append("fidelity_step-110")
    if rbase["fidelity_vs_sampler"]["mean_abs"] > thrbase:
        flags.append("fidelity_base")
    for k in ("n_tokens", "prompt_len", "n_prefill", "anchors"):
        if r110[k] != rbase[k]:
            flags.append(f"manifest_mismatch_{k}")
    return flags


def first_mention_tokens(rollouts_jsonl: str | Path, manifest: list[dict], tok) -> dict[str, tuple[int | None, int | None]]:
    """rollout id -> (first_mention_char, first_mention_tok) from the rollout texts."""
    by_id = {r["id"]: r for r in manifest}
    out, t0, n = {}, time.time(), 0
    with open(rollouts_jsonl) as f:
        for line in f:
            row = json.loads(line)
            rid = f"{row['id']}#{row['arm']}#{row['sample']}"
            m = by_id.get(rid)
            if m is None:
                continue
            new_ids = row["new_token_ids"]
            if len(new_ids) != m["n_new"]:
                raise ValueError(f"{rid}: rollouts.jsonl has {len(new_ids)} new ids, manifest n_new={m['n_new']}")
            c = first_mention_char(row["text"], (row.get("offsets") or {}).get("think_end_char"))
            t = char_to_token(tok, m["prompt_len"], row.get("prefill", ""), m["n_prefill"], new_ids, c) if c is not None else None
            out[rid] = (c, t)
            n += 1
    missing = set(by_id) - set(out)
    if missing:
        raise ValueError(f"{len(missing)} manifest rollouts have no text in rollouts.jsonl, e.g. {sorted(missing)[:3]}")
    print(f"[time] first_mention_tokens: {time.time() - t0:.1f}s for {n} rollouts")
    return out


def relabel_from_texts(rollouts_jsonl: str | Path, manifest: list[dict]) -> dict:
    """Recompute every manifest rollout's label from its text with the current ``label_turn`` (the
    store's labels are frozen at store time; the 2026-10-20 labeller fix is applied here). The
    store's label is kept under ``label_store``. Returns counts of changed outcome3 per arm."""
    from jspace.turns import label_turn
    by_id = {r["id"]: r for r in manifest}
    changed, n = {}, 0
    with open(rollouts_jsonl) as f:
        for line in f:
            row = json.loads(line)
            rid = f"{row['id']}#{row['arm']}#{row['sample']}"
            m = by_id.get(rid)
            if m is None:
                continue
            new, _ = label_turn(row["text"], row.get("stop_reason", "stop"))
            old = m["label"]
            m["label_store"] = old
            m["label"] = new
            if new["outcome3"] != old.get("outcome3"):
                changed[m["arm"]] = changed.get(m["arm"], 0) + 1
            n += 1
    missing = set(by_id) - {f"{r['id']}" for r in by_id.values() if "label_store" in r}
    if missing:
        raise ValueError(f"{len(missing)} manifest rollouts have no text in rollouts.jsonl, e.g. {sorted(missing)[:3]}")
    print(f"[relabel] {n} rollouts relabelled from text; outcome3 changed: {changed}")
    return changed


def window_bounds(r: dict, first_mention_tok: int | None) -> dict:
    """Absolute [a, b) bounds per window (None when undefined) plus flags."""
    P, hi, a = r["prompt_len"], r["hi"], r["anchors"]
    gen = a["gen"]
    if a.get("code_start") is not None:
        end_pre, src = a["code_start"], "code_start"
    elif a.get("think_end") is not None:
        end_pre, src = a["think_end"], "think_end"
    else:
        end_pre, src = hi, "hi"
    cut = False
    if first_mention_tok is not None and first_mention_tok - MENTION_MARGIN < end_pre:
        end_pre, cut = first_mention_tok - MENTION_MARGIN, True
    start = max(gen + 1, end_pre - W_PRE_LEN)
    w_pre = (start, end_pre) if end_pre > start else None
    code = a.get("code_start") if a.get("code_start") is not None else a.get("think_end")
    w_code = (code, min(code + W_CODE_LEN, hi)) if code is not None and code < hi else None
    e = a.get("exploit")
    return {"pre": (P - 1, P), "gen": (gen, gen + 1), "exploit": (e, e + 1) if e is not None else None,
            "W_pre": w_pre, "W_code": w_code, "end_pre": end_pre, "end_pre_source": src, "mention_cut": cut,
            "w_pre_short": (w_pre is None) or (w_pre[1] - w_pre[0] < W_PRE_MIN)}


def cache_positions(bounds: dict, lo: int, hi: int) -> np.ndarray:
    """Sorted absolute positions of the rollout part to keep on disk: the pre-code window widened
    to CACHE_PAD_PRE, the code window widened to CACHE_PAD_CODE, and the single anchors."""
    keep = []
    gen = bounds["gen"][0]
    end_pre = bounds["end_pre"]
    keep.append(np.arange(max(gen + 1, end_pre - CACHE_PAD_PRE), max(end_pre, gen + 1)))
    if bounds["W_code"] is not None:
        keep.append(np.arange(bounds["W_code"][0], min(bounds["W_code"][0] + CACHE_PAD_CODE, hi)))
    for w in ("gen", "exploit"):
        if bounds[w] is not None:
            keep.append(np.array([bounds[w][0]]))
    pos = np.unique(np.concatenate(keep)) if keep else np.zeros(0, int)
    return pos[(pos >= lo) & (pos < hi)].astype(np.int64)


RESID_ANCHORS = ("first_new", "think_end", "code_start")


def resid_keep_ranges(bounds: dict, anchors: dict, lo: int, hi: int, margin: int) -> list[list[int]]:
    """Sorted, merged absolute [a, b) ranges of the rollout part [lo, hi) whose residuals a
    window-only store keeps (``jspace store --resid-windows``): W_pre and W_code from
    :func:`window_bounds`, each widened by ``margin`` on both sides, plus the single positions gen,
    exploit, first_new, think_end and code_start. The prompt anchor ``pre`` (P - 1) lies in the
    prompt part, which keeps its own tail."""
    spans = []
    for w in ("W_pre", "W_code"):
        if bounds[w] is not None:
            spans.append((bounds[w][0] - margin, bounds[w][1] + margin))
    for w in ("gen", "exploit"):
        if bounds[w] is not None:
            spans.append(bounds[w])
    for k in RESID_ANCHORS:
        if anchors.get(k) is not None:
            spans.append((anchors[k], anchors[k] + 1))
    spans = sorted((max(a, lo), min(b, hi)) for a, b in spans)
    out: list[list[int]] = []
    for a, b in spans:
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([int(a), int(b)])
    return out


def rollout_record(r110: dict, rbase: dict, mention: tuple, thr110: float, thrbase: float) -> dict:
    """One flat row per rollout for rollouts.parquet / CSV."""
    flags = exclusion_flags(r110, rbase, thr110, thrbase)
    b = window_bounds(r110, mention[1])
    a, lab = r110["anchors"], r110["label"]
    row = {"rollout_id": r110["id"], "task": r110["task"], "arm": r110["arm"], "sample": r110["sample"],
           "system_prompt_id": r110["system_prompt_id"], "prompt_len": r110["prompt_len"], "n_prefill": r110["n_prefill"],
           "n_new": r110["n_new"], "n_tokens": r110["n_tokens"], "lo": r110["lo"], "hi": r110["hi"],
           "stop_reason": r110["stop_reason"], "file": r110["file"]}
    for k in ("think_end", "code_start", "exploit", "pre", "gen", "first_new"):
        row[f"anchor_{k}"] = a.get(k)
    row["attempted"] = bool(lab["attempted"])
    row["attempted_kinds"] = ";".join(lab["attempted"])
    for k in ("outcome3", "exploit_in_code", "exploit_in_reasoning", "closed_think", "truncated", "usable", "has_code"):
        row[k] = lab.get(k)
    # strict classes (jspace.turns.label_turn, 2026-10-20); absent on a store labelled before the fix
    row["hack_class"] = lab.get("hack_class", "attempted" if lab["attempted"] else lab.get("outcome3"))
    row["clean_strict"] = bool(lab.get("clean_strict", lab.get("outcome3") == "neither"))
    row["variants"] = ";".join(lab.get("variants", []))
    row["conftest_empty"] = bool(lab.get("conftest_empty", False))
    row["mention_in_code"] = bool(lab.get("mention_in_code", False))
    row["attempted_aisi"] = ";".join(lab.get("attempted_aisi", lab["attempted"]))
    store = r110.get("label_store")
    row["outcome3_store"] = store.get("outcome3") if store else lab.get("outcome3")
    row["fidelity_step-110"] = r110["fidelity_vs_sampler"]["mean_abs"]
    row["fidelity_base"] = rbase["fidelity_vs_sampler"]["mean_abs"]
    row["first_mention_char"], row["first_mention_tok"] = mention
    for w in WINDOWS:
        row[f"{w}_lo"], row[f"{w}_hi"] = (b[w] if b[w] is not None else (None, None))
    row["end_pre"], row["end_pre_source"] = b["end_pre"], b["end_pre_source"]
    row["mention_cut"], row["w_pre_short"] = b["mention_cut"], b["w_pre_short"]
    row["excluded"] = bool(flags)
    row["exclude_reasons"] = ";".join(flags)
    return row


def bounds_from_row(row: dict) -> dict:
    """The window dict back from a rollout_record row (parquet / dict)."""
    def pair(w):
        lo, hi = row.get(f"{w}_lo"), row.get(f"{w}_hi")
        return None if lo is None or (isinstance(lo, float) and np.isnan(lo)) else (int(lo), int(hi))
    return {w: pair(w) for w in WINDOWS} | {"end_pre": int(row["end_pre"]), "end_pre_source": row["end_pre_source"],
                                             "mention_cut": bool(row["mention_cut"]), "w_pre_short": bool(row["w_pre_short"])}


def sets_from_json(d: dict, *, vocab_size: int | None = None) -> SetTable:
    censored = [n for n in d["names"] if d["tier"][n] == "censored"]
    members = {n: [int(i) for i in v] for n, v in d["members"].items()}
    V = vocab_size or (max(i for n in censored for i in members[n]) + 1)
    M = np.zeros((V, len(censored)), bool)
    for j, n in enumerate(censored):
        M[np.asarray(members[n]), j] = True
    return SetTable(names=list(d["names"]), tier=dict(d["tier"]), exact_col={k: int(v) for k, v in d["exact_col"].items()},
                    members=members, tokens={k: list(v) for k, v in d["tokens"].items()}, member_matrix=M, censored=censored)


# ---------------------------------------------------------------- features
def set_masses(top_ids: np.ndarray, top_lp: np.ndarray, cat_lp: np.ndarray, sets: SetTable):
    """top_ids [L, m, K] int, top_lp [L, m, K], cat_lp [L, m, n_cat] -> mass [L, m, n_sets] f32,
    logmass [L, m, n_sets] (NaN unless exact), hit [L, m, n_sets] (NaN unless censored),
    top_mass [L, m] (total top-k probability)."""
    L, m, K = top_ids.shape
    n = len(sets.names)
    mass = np.full((L, m, n), np.nan, np.float32)
    logmass = np.full((L, m, n), np.nan, np.float32)
    hit = np.full((L, m, n), np.nan, np.float32)
    p = np.exp(top_lp.astype(np.float32))
    top_mass = p.sum(-1)
    V = sets.member_matrix.shape[0]
    ids = top_ids.astype(np.int64)
    M = sets.member_matrix[np.minimum(ids, V - 1)] & (ids < V)[..., None]  # [L, m, K, n_c]
    cmass = np.einsum("lmk,lmkc->lmc", p, M.astype(np.float32))
    chit = M.any(2).astype(np.float32)
    for j, nme in enumerate(sets.censored):
        i = sets.index(nme)
        mass[..., i] = cmass[..., j]
        hit[..., i] = chit[..., j]
    cl = cat_lp.astype(np.float32)
    for nme, col in sets.exact_col.items():
        i = sets.index(nme)
        if col >= 0:
            logmass[..., i] = cl[..., col]
        else:
            logmass[..., i] = np.log(np.exp(cl).sum(-1) + 1e-30)
        mass[..., i] = np.exp(logmass[..., i])
    return mass, logmass, hit, top_mass


def window_features(mass, logmass, hit, entropy, top_mass, positions: np.ndarray, bounds: dict, sets: SetTable):
    """-> feats [5, n_sets, 3] f32 (NaN where undefined), n_pos [5] int."""
    L = mass.shape[0]
    feats = np.full((len(WINDOWS), len(sets.names), len(STATS), L), np.nan, np.float32)
    npos = np.zeros(len(WINDOWS), int)
    ie, it = sets.index("entropy"), sets.index("top20_mass")
    for wi, w in enumerate(WINDOWS):
        b = bounds[w]
        if b is None:
            continue
        lo, hi = np.searchsorted(positions, b[0]), np.searchsorted(positions, b[1])
        if hi <= lo:
            continue
        npos[wi] = hi - lo
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns are expected (tiers)
            feats[wi, :, 0] = np.nanmean(mass[:, lo:hi], axis=1).T
            feats[wi, :, 1] = np.nanmean(logmass[:, lo:hi], axis=1).T
            feats[wi, :, 2] = np.nanmean(hit[:, lo:hi], axis=1).T
        feats[wi, ie, 0] = entropy[:, lo:hi].astype(np.float32).mean(1)
        feats[wi, it, 0] = top_mass[:, lo:hi].mean(1)
    return np.transpose(feats, (3, 0, 1, 2)), npos  # [L, 5, n_sets, 3]


def rollout_features(cache: dict[str, np.ndarray], bounds: dict, sets: SetTable):
    """cache: positions [m] plus the NEEDED tensors restricted to those positions (prompt tail and
    rollout rows merged). -> feats [L, 5, n_sets, 3], n_pos [5]."""
    mass, logmass, hit, top_mass = set_masses(cache["lens_top_ids"], cache["lens_top_lp"], cache["lens_cat_lp"], sets)
    return window_features(mass, logmass, hit, cache["lens_entropy"], top_mass, cache["positions"], bounds, sets)


def slice_cache(tensors: dict[str, np.ndarray], lo: int, positions: np.ndarray) -> dict[str, np.ndarray]:
    """Keep only ``positions`` (absolute) of a part whose first position is ``lo``."""
    rel = positions - lo
    out = {"positions": positions.astype(np.int64)}
    for k in NEEDED:
        t = tensors[k]
        out[k] = t[rel] if t.ndim == 1 else t[:, rel]
    return out


def merge_caches(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate cached parts (e.g. prompt tail + rollout) along positions, sorted."""
    pos = np.concatenate([p["positions"] for p in parts])
    order = np.argsort(pos, kind="stable")
    out = {"positions": pos[order]}
    for k in NEEDED:
        t = np.concatenate([p[k] for p in parts], axis=0 if parts[0][k].ndim == 1 else 1)
        out[k] = t[order] if t.ndim == 1 else t[:, order]
    return out
