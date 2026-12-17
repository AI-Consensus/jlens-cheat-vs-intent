"""Within-prompt separation statistics for the trace test (hypothesis B: does the readout of a
trace that leads to hacking differ from one that does not, from the same prompt?).

``within_prompt_auroc`` compares only rollouts of the same prompt: over every (positive, negative)
pair from one prompt, the fraction of pairs where the positive scores higher (ties count 1/2),
averaged over prompts with equal weight. 0.5 = no separation. The null shuffles labels within each
prompt. Vectorised over trailing cell axes; numpy only.
"""
from __future__ import annotations

import numpy as np

from jspace.shiftstats import _flat, _perm_p, stratified_permutation


def _pairs(prompt_idx: np.ndarray, label: np.ndarray):
    """Index arrays (pos_i, neg_i, prompt_of_pair) over all within-prompt (1, 0) pairs."""
    pos_i, neg_i, pp = [], [], []
    for p in np.unique(prompt_idx):
        rows = np.flatnonzero(prompt_idx == p)
        a, b = rows[label[rows] == 1], rows[label[rows] == 0]
        if len(a) == 0 or len(b) == 0:
            continue
        for i in a:
            for j in b:
                pos_i.append(i); neg_i.append(j); pp.append(p)
    return np.array(pos_i, int), np.array(neg_i, int), np.array(pp, int)


def _pair_auroc(xf: np.ndarray, pos_i, neg_i, pp) -> np.ndarray:
    """Mean over prompts of the within-prompt pair win rate; [cells]."""
    gt = (xf[pos_i] > xf[neg_i]).astype(np.float64) + 0.5 * (xf[pos_i] == xf[neg_i])
    both_nan = ~(np.isfinite(xf[pos_i]) & np.isfinite(xf[neg_i]))
    gt[both_nan] = np.nan
    codes, inv = np.unique(pp, return_inverse=True)
    ind = np.zeros((len(codes), len(pp)))
    ind[inv, np.arange(len(pp))] = 1.0
    fin = np.isfinite(gt)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_prompt = (ind @ np.where(fin, gt, 0.0)) / (ind @ fin.astype(np.float64))  # [prompts, cells]
        return np.nanmean(per_prompt, axis=0)


def within_prompt_auroc(x: np.ndarray, prompt_idx: np.ndarray, label: np.ndarray, *, n_perm: int = 1000,
                        seed: int = 0) -> dict:
    """x [n_rollouts, *cells]; label 1 / 0 / other (excluded). Returns {"auroc", "p", "n_prompts",
    "n_pairs", "null_q95": 95th percentile of |auroc - 0.5| over the permutations (per cell),
    "null_max_q95": the same for the max over all cells (the map-wide floor)}."""
    xf, cells = _flat(x)
    prompt_idx = np.asarray(prompt_idx)
    label = np.asarray(label)
    use = (label == 0) | (label == 1)
    pos_i, neg_i, pp = _pairs(prompt_idx[use], label[use])
    xu = xf[use]
    if len(pp) == 0:
        nan = np.full(cells, np.nan)
        return {"auroc": nan, "p": nan, "n_prompts": 0, "n_pairs": 0, "null_q95": nan, "null_max_q95": np.nan}
    obs = _pair_auroc(xu, pos_i, neg_i, pp)
    # null: shuffle labels within prompt, recompute pairs on the shuffled labels
    rng = np.random.default_rng(seed)
    lab = label[use]
    pidx = prompt_idx[use]
    perms = stratified_permutation(rng, pidx, n_perm)  # [n_perm, n_use] permutations within prompt
    null = np.empty((n_perm, xu.shape[1]))
    for k in range(n_perm):
        lk = lab[perms[k]]
        a, b, q = _pairs(pidx, lk)
        null[k] = _pair_auroc(xu, a, b, q)
    dev = np.abs(null - 0.5)
    return {"auroc": obs.reshape(cells), "p": _perm_p(obs - 0.5, null - 0.5).reshape(cells),
            "n_prompts": int(len(np.unique(pp))), "n_pairs": int(len(pp)),
            "null_q95": np.nanpercentile(dev, 95, axis=0).reshape(cells),
            "null_max_q95": float(np.nanpercentile(np.nanmax(dev, axis=1), 95))}
