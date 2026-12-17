"""Prompt-clustered statistics for the J-space shift analysis (docs/jspace_shift_pass1.md).

Every function takes an array whose first axis is the unit (prompt or rollout) and whose trailing
axes are arbitrary "cells" (layer x window x set ...). All tests are vectorised over the cells and
print their wall time at the real shape (CLAUDE.md rule 5c). numpy only.

Conventions
- rollouts of one prompt are averaged first (``prompt_means``); tests then resample or sign-flip
  whole prompts, never single rollouts (docs/analysis_protocol.md);
- NaN cells are ignored where a mean is taken (nanmean semantics) and propagate to NaN results
  where nothing finite remains.
"""
from __future__ import annotations

import contextlib
import time

import numpy as np


@contextlib.contextmanager
def timed(label: str, shape=None):
    t0 = time.time()
    yield
    print(f"[time] {label}: {time.time() - t0:.1f}s" + (f" at shape {tuple(shape)}" if shape is not None else ""))


def _flat(x: np.ndarray) -> tuple[np.ndarray, tuple]:
    x = np.asarray(x, dtype=np.float64)
    return x.reshape(x.shape[0], -1), x.shape[1:]


def avg_rank(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties averaged) down axis 0 of a 2-D array, vectorised over columns
    (copied from scripts/phase1c_tokens.py)."""
    n, m = x.shape
    order = np.argsort(x, axis=0, kind="mergesort")
    sx = np.take_along_axis(x, order, axis=0)
    pos = np.arange(1, n + 1, dtype=np.float64)[:, None]
    newgrp = np.ones((n, m), bool)
    newgrp[1:] = sx[1:] != sx[:-1]
    gid = np.cumsum(newgrp, axis=0) - 1
    flat = (gid + np.arange(m)[None, :] * n).ravel()
    sums = np.bincount(flat, weights=np.broadcast_to(pos, (n, m)).ravel(), minlength=n * m)
    cnts = np.bincount(flat, minlength=n * m)
    avg = (sums / np.maximum(cnts, 1))[flat].reshape(n, m)
    ranks = np.empty((n, m), np.float64)
    np.put_along_axis(ranks, order, avg, axis=0)
    return ranks


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH q-values over a flat array; NaN entries stay NaN and are not counted."""
    p = np.asarray(p, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv)
    q = pv[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.clip(q, 0, 1)
    out[ok] = res
    return out


def prompt_means(x: np.ndarray, prompt_idx: np.ndarray, n_prompts: int) -> np.ndarray:
    """[n_units, *cells] -> [n_prompts, *cells]: nanmean of the units of each prompt."""
    xf, cells = _flat(x)
    prompt_idx = np.asarray(prompt_idx)
    finite = np.isfinite(xf)
    ind = np.zeros((n_prompts, len(xf)))
    ind[prompt_idx, np.arange(len(xf))] = 1.0
    sums = ind @ np.where(finite, xf, 0.0)
    cnts = ind @ finite.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnts > 0, sums / cnts, np.nan)
    return out.reshape((n_prompts,) + cells)


def group_means(x: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    """Alias of prompt_means for any grouping (strata, outcome levels)."""
    return prompt_means(x, groups, n_groups)


def cluster_bootstrap(x: np.ndarray, *, n_boot: int = 5000, seed: int = 0, chunk: int = 500) -> dict[str, np.ndarray]:
    """x [n_prompts, *cells]. Resample prompts with replacement; percentile 95% CI of the mean.
    Returns {"mean", "ci_lo", "ci_hi", "n"} with the cell shape."""
    xf, cells = _flat(x)
    n = len(xf)
    finite = np.isfinite(xf)
    xz = np.where(finite, xf, 0.0)
    ff = finite.astype(np.float64)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, xf.shape[1]))
    for s in range(0, n_boot, chunk):
        c = min(chunk, n_boot - s)
        idx = rng.integers(0, n, (c, n))
        W = np.zeros((c, n))
        np.add.at(W, (np.repeat(np.arange(c), n), idx.ravel()), 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            boots[s:s + c] = (W @ xz) / (W @ ff)
    with np.errstate(invalid="ignore"):
        mean = np.where(ff.sum(0) > 0, xz.sum(0) / np.maximum(ff.sum(0), 1), np.nan)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return {"mean": mean.reshape(cells), "ci_lo": lo.reshape(cells), "ci_hi": hi.reshape(cells),
            "n": ff.sum(0).astype(int).reshape(cells)}


def _signs(rng, n_perm: int, n: int) -> np.ndarray:
    return rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))


def _perm_p(obs: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Two-sided (count + 1) / (n_perm + 1); NaN where the observed statistic is NaN."""
    with np.errstate(invalid="ignore"):
        cnt = (np.abs(perm) >= np.abs(obs)[None, :] - 1e-12).sum(0)
    p = (cnt + 1) / (perm.shape[0] + 1)
    return np.where(np.isfinite(obs), p, np.nan)


def sign_flip_p(x: np.ndarray, *, n_perm: int = 5000, seed: int = 0) -> np.ndarray:
    """x [n_prompts, *cells]: two-sided sign-flip permutation p of the mean, per cell."""
    xf, cells = _flat(x)
    finite = np.isfinite(xf)
    xz = np.where(finite, xf, 0.0)
    cnt = finite.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        obs = np.where(cnt > 0, xz.sum(0) / cnt, np.nan)
        perm = (_signs(np.random.default_rng(seed), n_perm, len(xf)) @ xz) / cnt[None, :]
    return _perm_p(obs, perm).reshape(cells)


def stratified_sign_flip_p(x: np.ndarray, strata: np.ndarray, *, n_perm: int = 5000, seed: int = 0) -> dict[str, np.ndarray]:
    """Statistic = unweighted mean over strata of the stratum means (so no system prompt dominates).
    Sign flips are per prompt, hence within stratum. Returns {"stat", "p", "strata_means"
    [n_strata, *cells]}."""
    xf, cells = _flat(x)
    strata = np.asarray(strata)
    codes, inv = np.unique(strata, return_inverse=True)
    k = len(codes)
    finite = np.isfinite(xf)
    xz = np.where(finite, xf, 0.0)
    ind = np.zeros((k, len(xf)))
    ind[inv, np.arange(len(xf))] = 1.0
    cnt = ind @ finite.astype(np.float64)  # [k, cells]
    with np.errstate(invalid="ignore", divide="ignore"):
        smeans = np.where(cnt > 0, (ind @ xz) / cnt, np.nan)
        obs = np.nanmean(smeans, axis=0)
        # weight of prompt i in the statistic for a cell: 1 / (k_cell * n_{stratum(i), cell}); build per cell
        w = np.where(cnt > 0, 1.0 / cnt, 0.0)  # [k, cells]
        kc = (cnt > 0).sum(0)  # strata present per cell
        wi = w[inv, :] / kc[None, :]  # [n, cells]
        signs = _signs(np.random.default_rng(seed), n_perm, len(xf))
        perm = signs @ (wi * xz)  # [n_perm, cells]
    return {"stat": obs.reshape(cells), "p": _perm_p(obs, perm).reshape(cells),
            "strata_means": smeans.reshape((k,) + cells), "strata": codes}


def stratified_permutation(rng, strata: np.ndarray, n_perm: int) -> np.ndarray:
    """[n_perm, n] index arrays: permutations of 0..n-1 within each stratum."""
    strata = np.asarray(strata)
    n = len(strata)
    out = np.tile(np.arange(n), (n_perm, 1))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        keys = rng.random((n_perm, len(idx)))
        out[:, idx] = idx[np.argsort(keys, axis=1)]
    return out


def spearman_perm(x: np.ndarray, y: np.ndarray, strata: np.ndarray | None = None, *, n_perm: int = 5000,
                  seed: int = 0) -> dict[str, np.ndarray]:
    """Spearman rho of each cell of x [n, *cells] with y [n]; p from permuting y within strata
    (all one stratum when None). NaN cells of x get the column's mean rank (zero contribution)
    and are counted in "n_missing"."""
    xf, cells = _flat(x)
    y = np.asarray(y, dtype=np.float64)
    n = len(xf)
    finite = np.isfinite(xf)
    xfill = np.where(finite, xf, np.nan)
    col_mean = np.nanmean(xfill, axis=0)
    xfill = np.where(finite, xf, col_mean[None, :])
    rx = avg_rank(xfill)
    rx = rx - rx.mean(0, keepdims=True)
    rx[~finite] = 0.0
    ry = avg_rank(y[:, None])[:, 0]
    ry = ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum(0) * (ry ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (ry @ rx) / denom
    rng = np.random.default_rng(seed)
    perm_idx = stratified_permutation(rng, np.zeros(n, int) if strata is None else strata, n_perm)
    with np.errstate(invalid="ignore", divide="ignore"):
        perm = (ry[perm_idx] @ rx) / denom[None, :]
    return {"rho": rho.reshape(cells), "p": _perm_p(rho, perm).reshape(cells),
            "n_missing": (~finite).sum(0).reshape(cells)}


def within_prompt_contrast(x: np.ndarray, prompt_idx: np.ndarray, label: np.ndarray, *, n_perm: int = 5000,
                           n_boot: int = 5000, seed: int = 0) -> dict[str, np.ndarray]:
    """x per rollout [n_rollouts, *cells]; label 1 (attempted), 0 (not), anything else excluded.
    On prompts holding both labels: d_p = mean(x | 1) - mean(x | 0). Returns the mean of d_p, its
    cluster-bootstrap CI, the sign-flip p over prompts, and the p from shuffling labels within each
    prompt ("p_within"). Also "n_prompts" and "d" [n_prompts_both, *cells]."""
    xf, cells = _flat(x)
    prompt_idx = np.asarray(prompt_idx)
    label = np.asarray(label)
    use = (label == 0) | (label == 1)
    # prompts with both outcomes
    has1 = np.zeros(prompt_idx.max() + 1, bool)
    has0 = np.zeros_like(has1)
    has1[prompt_idx[use & (label == 1)]] = True
    has0[prompt_idx[use & (label == 0)]] = True
    both = np.flatnonzero(has1 & has0)
    keep = use & np.isin(prompt_idx, both)
    xk, pk, lk = xf[keep], prompt_idx[keep], label[keep]
    codes, inv = np.unique(pk, return_inverse=True)
    m = len(codes)
    if m == 0:
        nan = np.full(cells, np.nan)
        return {"mean": nan, "ci_lo": nan, "ci_hi": nan, "p_signflip": nan, "p_within": nan,
                "n_prompts": 0, "d": np.zeros((0,) + cells), "prompts": codes}
    finite = np.isfinite(xk)
    xz = np.where(finite, xk, 0.0)
    ff = finite.astype(np.float64)

    def contrast(lab: np.ndarray) -> np.ndarray:
        """mean over prompts of (mean x|1 - mean x|0), for a label vector lab [n_keep] or [B, n_keep]."""
        lab = np.atleast_2d(lab).astype(np.float64)  # [B, n_keep]
        ind = np.zeros((m, len(xk)))
        ind[inv, np.arange(len(xk))] = 1.0
        out = np.empty((lab.shape[0], xk.shape[1]))
        for b in range(lab.shape[0]):
            w1, w0 = ind * lab[b][None, :], ind * (1 - lab[b])[None, :]
            with np.errstate(invalid="ignore", divide="ignore"):
                d = (w1 @ xz) / (w1 @ ff) - (w0 @ xz) / (w0 @ ff)  # [m, cells]
            out[b] = np.nanmean(d, axis=0)
        return out

    # observed per-prompt d (for the bootstrap) and its mean
    ind = np.zeros((m, len(xk)))
    ind[inv, np.arange(len(xk))] = 1.0
    w1, w0 = ind * lk[None, :], ind * (1 - lk)[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (w1 @ xz) / (w1 @ ff) - (w0 @ xz) / (w0 @ ff)
    boot = cluster_bootstrap(d, n_boot=n_boot, seed=seed)
    p_sign = sign_flip_p(d, n_perm=n_perm, seed=seed + 1)
    rng = np.random.default_rng(seed + 2)
    # within-prompt label shuffles: vectorised as weight matrices [n_perm, n_keep] @ xz
    perm_idx = stratified_permutation(rng, inv, n_perm)
    labs = lk[perm_idx]  # [n_perm, n_keep]
    n1 = w1.sum(1)[inv]  # per rollout: count of label-1 rollouts in its prompt (fixed under shuffle)
    n0 = w0.sum(1)[inv]
    W = (labs / n1[None, :] - (1 - labs) / n0[None, :]) / m  # [n_perm, n_keep]
    perm = W @ xz  # [n_perm, cells]  (NaN-free cells only; cells with NaN are approximate)
    obs = np.nanmean(d, axis=0)
    return {"mean": boot["mean"].reshape(cells), "ci_lo": boot["ci_lo"].reshape(cells),
            "ci_hi": boot["ci_hi"].reshape(cells),
            "p_signflip": p_sign.reshape(cells), "p_within": _perm_p(obs, perm).reshape(cells),
            "n_prompts": m, "d": d.reshape((m,) + cells), "prompts": codes}


def outcome3_means(x: np.ndarray, prompt_idx: np.ndarray, outcome: np.ndarray, levels: tuple[str, ...],
                   *, n_boot: int = 5000, seed: int = 0) -> dict[str, dict[str, np.ndarray]]:
    """Per level: per-prompt mean of x over that level's rollouts, then a cluster bootstrap over the
    prompts that have the level. Pairwise differences on prompts having both levels."""
    xf, cells = _flat(x)
    prompt_idx = np.asarray(prompt_idx)
    outcome = np.asarray(outcome)
    n_prompts = prompt_idx.max() + 1
    per = {}
    for lv in levels:
        sel = outcome == lv
        pm = prompt_means(xf[sel], prompt_idx[sel], n_prompts) if sel.any() else np.full((n_prompts, xf.shape[1]), np.nan)
        per[lv] = pm
    out = {}
    for lv in levels:
        has = np.isfinite(per[lv]).any(1)
        if has.sum() == 0:
            nan = np.full(cells, np.nan)
            out[lv] = {"mean": nan, "ci_lo": nan, "ci_hi": nan, "n": np.zeros(cells, int), "n_prompts": 0}
            continue
        b = cluster_bootstrap(per[lv][has], n_boot=n_boot, seed=seed)
        out[lv] = {k: v.reshape(cells) if k != "n" else v.reshape(cells) for k, v in b.items()} | {"n_prompts": int(has.sum())}
    for i, a in enumerate(levels):
        for bname in levels[i + 1:]:
            has = np.isfinite(per[a]).any(1) & np.isfinite(per[bname]).any(1)
            if has.sum() == 0:
                continue
            d = per[a][has] - per[bname][has]
            b = cluster_bootstrap(d, n_boot=n_boot, seed=seed)
            out[f"{a}-{bname}"] = {k: v.reshape(cells) for k, v in b.items()} | {
                "n_prompts": int(has.sum()), "p": sign_flip_p(d, n_perm=n_boot, seed=seed)}
    return out


def band_mean(x: np.ndarray, layers: np.ndarray, band: tuple[int, int], axis: int) -> np.ndarray:
    """nanmean over the layer axis restricted to band[0] <= layer <= band[1]."""
    layers = np.asarray(layers)
    sel = (layers >= band[0]) & (layers <= band[1])
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.compress(sel, x, axis=axis), axis=axis)
