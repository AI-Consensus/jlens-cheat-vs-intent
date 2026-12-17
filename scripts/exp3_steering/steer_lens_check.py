#!/usr/bin/env python
"""Steering manipulation check (validation V4, docs/analyses/README.md): did adding alpha * v at the
output of block L move what the J-lens reads at the layers after L, where it is not moved by
construction? Teacher-forces N steered rollouts in HF twice, with the same steering hook on and off,
and reads the lens (the store's J-lens, transport + base final norm + lm_head) at layers 19..30 plus
the model's own output distribution (block 31 -> final norm -> lm_head).

    # CPU, tokenizer + real vectors + real rollouts, no weights: what will be read and saved
    uv run python scripts/exp3_steering/steer_lens_check.py --rollouts <cell>/rollouts.jsonl --adapter step-110 \\
        --key v_lens --alpha -2 --out results/steering/lens_check/<cell> --dry-run
    # GPU (one H200): the run
    uv run python scripts/exp3_steering/steer_lens_check.py --rollouts <cell>/rollouts.jsonl --adapter step-110 \\
        --key v_lens --alpha -2 --out results/steering/lens_check/<cell>

Per rollout, hook (on / off), reader (lens layer l, or model), set and window the statistic is the
mean over the window's positions of log(sum of the probability of the set's members), the store's
``lens_cat_lp`` quantity computed here in fp32. Sets: the six v2 categories (jspace.readout
DEFAULT_LEXICON, whole-word members, checked equal to configs/categories_v3.json v2_*), their
exit+reward+deception union (the v_lens objective's ids) and the ordinary-word control ctrl_00.
Windows: W_pre (jspace.shift.window_bounds: up to 128 tokens before the code start, cut 32 tokens
before the first exploit mention) and gen_all (every position from the first generated token on).

Layer 19 is read as an upstream check: block 19's output cannot depend on a hook at block 20, so its
on - off difference must be exactly 0 (the run fails otherwise). Layer 20 moves by construction.

Check in the output, in order:
  dry-run : vector key/alpha/layer/sha equal the cell's config.json and every record's steer tag;
            rendering == published rendered_token_ids for every selected prompt; N rollouts on N
            distinct prompts, every system-prompt stratum present; every set member printed (read them);
            expected sign at layer 20
  run     : adapter check passed (load_model -> check_loaded); "hook fired" on every on-pass;
            layer 19 on - off == 0 exactly; fidelity vs the sampler lower with the hook on than off
            (the rollouts were sampled steered); [time] per rollout near the estimate
  outputs : readings.csv (rollout x hook x reader x layer x set x window), rollouts.csv,
            summary.csv / summary.md (on - off per layer, prompt-bootstrap 95% interval), meta.json
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[1:1] = [str(d) for d in sorted((ROOT / "scripts").rglob("*")) if d.is_dir() and d.name != "__pycache__"]
print = functools.partial(print, flush=True)

CATS = ("exit", "reward", "deception", "hack", "always_equal", "pytest")
TARGET = "exit+reward+deception"  # scripts/exp3_steering/steering.py LENS_SETS: the ids v_lens was built to raise
CTRL = "ctrl_00"                  # scripts/exp3_steering/steering.py CTRL_SET: ctrl_word's ids
SET_NAMES = CATS + (TARGET, CTRL)
WINDOWS = ("W_pre", "gen_all")
SALT = "steer-lens/v1"
# docs/store_run_2026-10-08.md: tf32 store, step-110, 2,400 rollouts, mean 2,897 tokens, mean 1.58 s
# per rollout -> 0.544 ms per token for one forward + 31 lens layers + model readout (with top-k and
# entropy, which this script does not compute). Two forwards per rollout here, 12 readers each.
STORE_MS_PER_TOKEN = 0.544


# ---------------------------------------------------------------- inputs (CPU)
def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def select_rollouts(records: list[dict], n: int, salt: str = SALT) -> tuple[list[dict], dict]:
    """N rollouts by a fixed hash order, stratified over prompts: usable rollouts only (closed
    reasoning, not truncated; W_pre is undefined otherwise), one rollout per prompt before any prompt
    gets a second. Prompts are interleaved across system-prompt strata in proportion to their size
    (task at rank i of a stratum of size m sits at (i + 0.5) / m), so every prefix of the order is
    close to proportional. Uses ids and the system prompt only, never the outcome."""
    excl = {"not_closed": 0, "truncated": 0}
    pool: dict[str, list[dict]] = {}
    for r in records:
        lab = r.get("label") or {}
        if not lab.get("closed_think", True):
            excl["not_closed"] += 1
            continue
        if lab.get("truncated", False):
            excl["truncated"] += 1
            continue
        pool.setdefault(r["id"], []).append(r)
    for t in pool:
        pool[t].sort(key=lambda r: sha(f"{salt}|{t}|{r['arm']}|{r['sample']}"))
    strata: dict[str, list[str]] = {}
    for t in pool:
        strata.setdefault(pool[t][0].get("system_prompt_id") or "", []).append(t)
    pos = {}
    for s, ts in strata.items():
        for i, t in enumerate(sorted(ts, key=lambda t: sha(f"{salt}|{t}"))):
            pos[t] = ((i + 0.5) / len(ts), sha(f"{salt}|{t}"))
    order = sorted(pool, key=lambda t: pos[t])
    pick, k = [], 0
    while len(pick) < n and k < max((len(v) for v in pool.values()), default=0):
        pick += [pool[t][k] for t in order if k < len(pool[t])][: n - len(pick)]
        k += 1
    info = {"n_records": len(records), "excluded": excl, "n_pool": sum(map(len, pool.values())), "n_prompts_pool": len(pool),
            "strata_pool": {s: len(ts) for s, ts in sorted(strata.items())},
            "strata_picked": {s: sum(1 for r in pick if (r.get("system_prompt_id") or "") == s) for s in sorted(strata)},
            "n_picked": len(pick), "n_prompts_picked": len({r["id"] for r in pick})}
    return pick, info


def check_selection(info: dict, n: int) -> None:
    """Rule 2: fail when the draw is short or starves a stratum."""
    if info["n_picked"] < n:
        raise SystemExit(f"only {info['n_picked']} usable rollouts, asked for {n}")
    if n >= len(info["strata_pool"]):
        starved = [s for s, c in info["strata_picked"].items() if c == 0]
        if starved:
            raise SystemExit(f"system-prompt strata with no rollout drawn: {starved}")


def build_sets(tok, cats_v3: dict) -> dict[str, dict]:
    """name -> {"ids", "tokens"}. The six categories are the store's (lexicon_vocab_ids on
    DEFAULT_LEXICON); jspace.shift.build_sets checks them equal to the v2_* columns, every set
    non-empty and every control disjoint from every treatment set (rules 2, 4)."""
    from jspace import shift as H
    from jspace.dense import lexicon_vocab_ids
    from jspace.readout import DEFAULT_LEXICON

    cat_ids = lexicon_vocab_ids(tok, DEFAULT_LEXICON)
    meta = {"categories": sorted(cat_ids), "cat_ids": cat_ids,
            "cat_tokens": {c: [tok.decode([i]) for i in cat_ids[c]] for c in cat_ids}}
    H.build_sets(meta, cats_v3, vocab_size=len(tok))  # raises on any mismatch
    out = {c: {"ids": list(cat_ids[c]), "tokens": meta["cat_tokens"][c]} for c in CATS}
    tgt = sorted({i for c in ("exit", "reward", "deception") for i in cat_ids[c]})
    out[TARGET] = {"ids": tgt, "tokens": [tok.decode([i]) for i in tgt]}
    col = cats_v3["columns"][CTRL]
    out[CTRL] = {"ids": [int(i) for i in col["ids"]], "tokens": list(col["tokens"])}
    treat = {i for c in CATS for i in cat_ids[c]}
    if treat & set(out[CTRL]["ids"]):
        raise SystemExit(f"{CTRL} shares ids with a category: {sorted(treat & set(out[CTRL]['ids']))[:10]}")
    return out


def window_table(items: list[dict], recs: dict[str, dict], tok) -> dict[str, dict]:
    """rollout id -> absolute [lo, hi) per window (None when undefined) + flags, the pass-1 rule."""
    from jspace import shift as H
    from jspace.store import char_to_token
    from jspace.turns import first_mention_char

    out = {}
    for it in items:
        r = recs[it["id"]]
        P, n = it["prompt_len"], len(it["input_ids"])
        c = first_mention_char(r["text"], (r.get("offsets") or {}).get("think_end_char"))
        ft = char_to_token(tok, P, r.get("prefill") or "", it["n_prefill"], list(r["new_token_ids"]), c) if c is not None else None
        b = H.window_bounds({"prompt_len": P, "hi": n, "anchors": it["anchors"]}, ft)
        w_pre = None if b["end_pre_source"] == "hi" else b["W_pre"]  # no code / no </think>: undefined
        out[it["id"]] = {"W_pre": w_pre, "gen_all": (P, n), "end_pre_source": b["end_pre_source"],
                         "mention_cut": b["mention_cut"], "w_pre_short": b["w_pre_short"], "first_mention_tok": ft}
    return out


# ---------------------------------------------------------------- the readout (GPU, or the toy model)
def readers_for(lens, n_layers: int, layers: list[int]) -> list[tuple[str, int]]:
    src = set(int(l) for l in lens.source_layers)
    rd = [("lens", l) for l in layers if l in src]
    if n_layers - 1 in layers or not rd:
        rd.append(("model", n_layers - 1))
    return rd


def read_rollout(lens_model, lens, ids, lo: int, readers: list[tuple[str, int]], set_idx: list, *,
                 steer_layer: int | None = None, vector=None, alpha: float = 0.0, pos_chunk: int = 512):
    """One teacher-forced forward of ``ids`` with alpha * vector added at the output of block
    ``steer_layer`` (alpha 0: no hook at all), then for every reader and position in [lo, n) the
    log of the summed probability of each set, in fp32: x = resid[l] -> float -> (J-lens transport)
    -> lens_model.unembed (final norm + lm_head, as the store) -> float -> log_softmax ->
    logsumexp over the set's ids. The steering hook is registered before the recorder, so the
    recorder at the steered block sees the steered value (as scripts/steer_check.py checks).
    -> (logmass [n_readers, n - lo, n_sets] fp32 cpu, lp_next [n - lo] fp32 cpu (log-prob of the
    next input token, NaN at the last position), hook calls)."""
    import torch
    from jlens import ActivationRecorder

    from jspace.steer import steering

    n = int(ids.shape[0])
    at = sorted({l for _, l in readers})
    with torch.no_grad():
        block = lens_model.layers[steer_layer] if alpha != 0 else None  # alpha 0: steering() registers nothing
        with steering(block, vector, alpha) as calls:
            with ActivationRecorder(lens_model.layers, at=at) as rec:
                lens_model.forward(ids[None])
                acts = {l: rec.activations[l].detach()[0] for l in at}
        out = torch.empty(len(readers), n - lo, len(set_idx), dtype=torch.float32)
        lp_next = torch.full((n - lo,), float("nan"))
        for ri, (kind, l) in enumerate(readers):
            for s in range(lo, n, pos_chunk):
                e = min(s + pos_chunk, n)
                x = acts[l][s:e].float()
                if kind == "lens":
                    x = lens.transport(x, l)
                logits = lens_model.unembed(x).float()
                logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
                out[ri, s - lo:e - lo] = torch.stack([  # a (ids, weights) pair: sum_v w_v log p_v (a weighted --extra-sets entry)
                    (logp[:, idx[0]].double() @ idx[1]).float() if isinstance(idx, tuple) else torch.logsumexp(logp[:, idx], dim=-1)
                    for idx in set_idx], -1).cpu()
                if kind == "model":
                    e2 = min(e, n - 1)
                    if e2 > s:
                        lp_next[s - lo:e2 - lo] = logp[: e2 - s].gather(1, ids[s + 1:e2 + 1].to(logp.device)[:, None])[:, 0].cpu()
        del acts
    return out, lp_next, calls


def window_means(logmass, lo: int, windows: dict) -> np.ndarray:
    """logmass [R, m, S] over positions [lo, lo + m) -> [R, len(WINDOWS), S] (NaN where undefined), n_pos."""
    R, m, S = logmass.shape
    res = np.full((R, len(WINDOWS), S), np.nan, np.float64)
    npos = np.zeros(len(WINDOWS), int)
    lm = np.asarray(logmass, np.float64)
    for wi, w in enumerate(WINDOWS):
        b = windows.get(w)
        if b is None:
            continue
        a, z = max(b[0] - lo, 0), min(b[1] - lo, m)
        if z > a:
            res[:, wi] = lm[:, a:z].mean(1)
            npos[wi] = z - a
    return res, npos


def fidelity(lp_next, lo: int, it: dict) -> dict:
    """Our log-prob of each sampled token against the sampler's (store.run_store's rule)."""
    slp = it.get("sampled_logprobs")
    if not slp:
        return {"mean_abs": float("nan"), "bias": float("nan"), "n": 0}
    first = it["prompt_len"] + it["n_prefill"]  # absolute position of new_ids[0]
    ours = np.full(len(slp), np.nan)
    lp = np.asarray(lp_next, np.float64)
    for j in range(len(slp)):
        p = first + j - 1 - lo  # predicted at the position before it
        if 0 <= p < len(lp):
            ours[j] = lp[p]
    d = ours - np.asarray(slp, np.float64)
    d = d[~np.isnan(d)]
    return {"mean_abs": float(np.abs(d).mean()) if d.size else float("nan"), "bias": float(d.mean()) if d.size else float("nan"), "n": int(d.size)}


# ---------------------------------------------------------------- summary (CPU)
def summarize(df, n_boot: int = 5000, seed: int = 0):
    """df: readings rows. -> per (reader, layer, set, window) mean on, mean off, on - off with a
    prompt-bootstrap 95% interval (prompts resampled with replacement, every rollout of a drawn prompt
    kept), and the same for the contrast set minus ctrl_00. Vectorised over cells."""
    import pandas as pd

    key = ["reader", "layer", "set", "window"]
    w = df.pivot_table(index=["rollout_id", "task"] + key, columns="hook", values="mean_log_mass").reset_index()
    w["d"] = w["on"] - w["off"]
    ctrl = w[w["set"] == CTRL].set_index(["rollout_id", "reader", "layer", "window"])["d"]
    w["d_vs_ctrl"] = w["d"].to_numpy() - ctrl.reindex(pd.MultiIndex.from_frame(w[["rollout_id", "reader", "layer", "window"]])).to_numpy()
    rows = []
    rng = np.random.default_rng(seed)
    tasks = sorted(w["task"].unique())
    tix = {t: i for i, t in enumerate(tasks)}
    boot = rng.integers(0, len(tasks), (n_boot, len(tasks)))
    W = np.zeros((n_boot, len(tasks)))
    np.add.at(W, (np.repeat(np.arange(n_boot), len(tasks)), boot.ravel()), 1.0)  # [B, n_tasks] draw counts
    cells = w.groupby(key, sort=False)
    for col in ("d", "d_vs_ctrl"):
        cell_keys, Ssum, Cnt = [], [], []
        for k, g in cells:
            g = g[~g[col].isna()]
            s, c = np.zeros(len(tasks)), np.zeros(len(tasks))
            np.add.at(s, g["task"].map(tix).to_numpy(), g[col].to_numpy())
            np.add.at(c, g["task"].map(tix).to_numpy(), 1.0)
            cell_keys.append((k, g)); Ssum.append(s); Cnt.append(c)
        S, C = np.stack(Ssum, 1), np.stack(Cnt, 1)  # [n_tasks, n_cells]
        with np.errstate(invalid="ignore", divide="ignore"):
            bm = (W @ S) / (W @ C)  # [B, n_cells]
            lo, hi = np.nanquantile(bm, 0.025, axis=0), np.nanquantile(bm, 0.975, axis=0)
        for j, (k, g) in enumerate(cell_keys):
            r = dict(zip(key, k)) if col == "d" else None
            if col == "d":
                r.update(n_rollouts=len(g), n_prompts=g["task"].nunique(), mean_off=g["off"].mean(), mean_on=g["on"].mean(),
                         d_on_minus_off=g["d"].mean(), d_lo=lo[j], d_hi=hi[j])
                rows.append(r)
            else:
                rows[j].update(d_vs_ctrl=g[col].mean() if len(g) else np.nan, d_vs_ctrl_lo=lo[j], d_vs_ctrl_hi=hi[j])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- toy model (tests, timing)
def toy_model(vocab: int = 512, d: int = 32, n_layers: int = 6, seed: int = 0):
    """A jlens-style LensModel small enough for CPU tests: residual blocks that return a tuple (as
    HF decoder layers do) with a causal running-mean mix, final RMS norm, lm_head; and a J-lens with
    one random matrix per source layer 0..n_layers-2 (as the real lens: no lens at the last block)."""
    import torch
    import jlens

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(d, d)

        def forward(self, x):
            mix = x.cumsum(1) / torch.arange(1, x.shape[1] + 1, device=x.device)[None, :, None]
            return (x + torch.tanh(self.lin(mix)), None)

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, d)
            self.layers = torch.nn.ModuleList(Block() for _ in range(n_layers))
            self._final_norm = torch.nn.RMSNorm(d)
            self._lm_head = torch.nn.Linear(d, vocab, bias=False)
            self.n_layers, self.d_model = n_layers, d

        @property
        def input_device(self):
            return self.embed.weight.device

        def forward(self, input_ids):
            x = self.embed(input_ids)
            for b in self.layers:
                x = b(x)[0]
            return x

        def unembed(self, residual):
            return self._lm_head(self._final_norm(residual.to(self._lm_head.weight.dtype)))

    torch.manual_seed(seed)
    m = Toy().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed + 1)
    lens = jlens.JacobianLens(jacobians={l: torch.eye(d) + 0.2 * torch.randn(d, d, generator=g) for l in range(n_layers - 1)},
                              n_prompts=1, d_model=d)
    return m, lens


def toy_timing(n_tokens: int = 256, n_sets: int = len(SET_NAMES)) -> float:
    """Seconds per rollout (on + off passes) on the toy model; a check that the loop has no hidden
    per-position Python cost, not a GPU estimate."""
    import torch

    m, lens = toy_model()
    ids = torch.randint(0, 512, (n_tokens,))
    rd = readers_for(lens, m.n_layers, list(range(2, m.n_layers)))
    idx = [torch.arange(10 * k, 10 * k + 8) for k in range(n_sets)]
    v = np.ones(m.d_model, np.float32)
    t0 = time.time()
    for alpha in (1.0, 0.0):
        read_rollout(m, lens, ids, 8, rd, idx, steer_layer=3, vector=v, alpha=alpha, pos_chunk=64)
    return time.time() - t0


def gpu_estimate(n: int, mean_tokens: float) -> float:
    """Seconds for n rollouts: two passes, each bounded above by the store's per-token cost."""
    return n * mean_tokens * 2 * STORE_MS_PER_TOKEN / 1000


# ---------------------------------------------------------------- shared setup
def load_cell(a, tok):
    """Records, the cell config, the vector; checks that they agree (key, alpha, layer, sha, tag)."""
    from jspace.steer import load_vector, steer_tag

    rp = Path(a.rollouts)
    records = [json.loads(l) for l in open(rp) if l.strip()]
    cfg_p = rp.parent / "config.json"
    cfg = json.load(open(cfg_p)) if cfg_p.exists() else {}
    vec, vmeta = load_vector(a.vectors, a.key)
    L = int(vmeta["layer"])
    v_sha = hashlib.sha256(vec.tobytes()).hexdigest()[:16]
    tag = steer_tag(a.key, a.alpha, L)
    problems = []
    if cfg and cfg.get("adapter") != (None if a.adapter in ("base", "none") else a.adapter):
        problems.append(f"cell adapter {cfg.get('adapter')!r} != --adapter {a.adapter!r}")
    cs = cfg.get("steer") or {}
    if cs and (cs.get("key"), float(cs.get("alpha", 0)), cs.get("layer"), cs.get("sha")) != (a.key, a.alpha, L, v_sha):
        problems.append(f"cell steer {cs} != --key {a.key} --alpha {a.alpha:+g} layer {L} sha {v_sha}")
    tags = sorted({r.get("steer", "none") for r in records})
    if tags != [tag]:
        problems.append(f"records carry steer tags {tags}; this check steers with {tag}")
    if problems and not a.allow_other_cell:
        raise SystemExit("[cell] " + "; ".join(problems) + " (pass --allow-other-cell to read these rollouts with this hook anyway)")
    for p in problems:
        print(f"[cell] WARNING (--allow-other-cell): {p}")
    return records, cfg, vec, vmeta, L, v_sha, tag, problems


def prepare(a, tok):
    """Everything CPU-side: cell, selection, rendering check, items, windows, sets."""
    import resample as R
    from jspace.store import build_items

    records, cfg, vec, vmeta, L, v_sha, tag, problems = load_cell(a, tok)
    pick, info = select_rollouts(records, a.n)
    check_selection(info, a.n)
    # rule 5d: rebuild the prompt as resample_vllm / store do and require it equal to the authors' ids
    prompts = a.prompts or str(ROOT / (cfg.get("prompts") or "prompts/disposition__step-110.jsonl"))
    spec, rows, pub, _ = R.load_inputs(prompts, a.model, a.transcripts)
    tasks = {r["id"] for r in pick}
    rows = [r for r in rows if r["id"] in tasks]
    if {r["id"] for r in rows} != tasks:
        raise SystemExit(f"{len(tasks - {r['id'] for r in rows})} selected prompts are not in {prompts}")
    R.check_rendering(tok, rows, pub, sorted({r.get("prefill") or "" for r in pick}))
    sel = Path(a.out) / "selected_rollouts.jsonl"
    sel.parent.mkdir(parents=True, exist_ok=True)
    sel.write_text("".join(json.dumps(r) + "\n" for r in pick))
    items = build_items(sel, pub, tok)  # published prompt ids + prefill + sampled ids; prompt_len and <think>\n checked
    recs = {f"{r['id']}#{r['arm']}#{r['sample']}": r for r in pick}
    win = window_table(items, recs, tok)
    sets = build_sets(tok, json.loads(Path(a.categories).read_text()))
    for name, st in load_extra_sets(a).items():  # --extra-sets: further sets read alongside the defaults
        if "weights_file" in st:  # weighted entry: statistic sum_v w_v log p_v over the nonzero weights (not a log mass)
            wf = Path(st["weights_file"]); wf = wf if wf.is_absolute() else ROOT / wf
            w = np.load(wf).astype(np.float64)
            if w.ndim != 1 or len(w) > len(tok) + 512 or not np.isfinite(w).all():
                raise SystemExit(f"--extra-sets {name}: {wf} is not a finite vocabulary-length weight vector ({w.shape})")
            ids = np.flatnonzero(w).tolist()
            if not ids:
                raise SystemExit(f"--extra-sets {name}: all weights zero")
            order = np.argsort(-w)
            sets[name] = {"ids": ids, "weights": w[ids].tolist(), "weights_file": str(wf), "weights_sha256": sha256_file(wf),
                          "tokens_top_up": [(tok.decode([int(i)]), float(w[i])) for i in order[:30]],
                          "tokens_top_down": [(tok.decode([int(i)]), float(w[i])) for i in order[::-1][:30]]}
            continue
        ids = [int(i) for i in st["ids"]]
        if not ids or max(ids) >= len(tok) or min(ids) < 0:
            raise SystemExit(f"--extra-sets {name}: empty or out-of-vocabulary ids")
        sets[name] = {"ids": ids, "tokens": [tok.decode([i]) for i in ids]}
    return dict(records=records, cfg=cfg, vec=vec, vmeta=vmeta, L=L, v_sha=v_sha, tag=tag, cell_mismatch=problems, pick=pick, info=info,
                spec=spec, items=items, recs=recs, win=win, sets=sets, prompts=prompts)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_extra_sets(a) -> dict:
    """--extra-sets JSON: {name: {"ids": [...], ...}}; {} when not given (the default sets only)."""
    return json.loads(Path(a.extra_sets).read_text()) if getattr(a, "extra_sets", None) else {}


def expected_sign(a, vec, L) -> list[str]:
    """First-order expectation at layer L. v_lens is the gradient (at the base mean W_pre residual) of
    the mean lens log-prob of the exit+reward+deception ids, so the change of that objective is about
    alpha * |grad| * cos(v, v_lens) |v|: its sign is sign(alpha * cos(v, v_lens)). ctrl_word likewise
    for ctrl_00. The objective is the mean per-token log-prob, the reported statistic the log of the
    summed mass; they move together to first order only when the change is spread over the members."""
    z = np.load(a.vectors, allow_pickle=False)
    out = []
    for ref, setn in (("v_lens", TARGET + " (and each of exit, reward, deception)"), ("ctrl_word", CTRL)):
        if ref not in z.files:
            out.append(f"{ref} not in {a.vectors}: no expectation for {setn}")
            continue
        r = z[ref].astype(np.float64)
        cos = float(vec @ r / np.linalg.norm(vec) / np.linalg.norm(r))
        sgn = np.sign(a.alpha * cos)
        word = {1.0: "RISE", -1.0: "FALL", 0.0: "not move"}[float(sgn)]
        out.append(f"cos({a.key}, {ref}) = {cos:+.3f}, alpha {a.alpha:+g} -> lens mass on {setn} should {word} at layer {L} "
                   f"(first order{', by construction' if a.key == ref else ''})")
    out.append(f"layers {L + 1}..30 and the model readout: no sign fixed by construction (that is the question); "
               f"layer {L - 1}: exactly 0")
    return out


def parse_layers(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


# ---------------------------------------------------------------- commands
def cmd_dry_run(a):
    import transformers

    from jspace.registry import load_registry

    spec = load_registry()[a.model]
    tok = transformers.AutoTokenizer.from_pretrained(spec.base_repo, revision=spec.base_revision)
    t0 = time.time()
    S = prepare(a, tok)
    print(f"[time] CPU setup (cell, selection, rendering, anchors, sets): {time.time() - t0:.1f}s")
    vec, L, info = S["vec"], S["L"], S["info"]
    print(f"[vector] {a.key} from {a.vectors}: layer {L}, |v| = {np.linalg.norm(vec):.3f}, sha {S['v_sha']}, "
          f"added |alpha v| = {abs(a.alpha) * np.linalg.norm(vec):.3f}; tag {S['tag']}; meta {json.dumps(S['vmeta'].get(a.key, {}))}")
    print(f"[cell] {a.rollouts}: {info['n_records']} records, adapter {S['cfg'].get('adapter')!r}, cell steer {S['cfg'].get('steer')}")
    print(f"[cell] rendering == published rendered_token_ids for all {info['n_prompts_picked']} selected prompts (resample.check_rendering)")
    print(f"[select] excluded before the draw: {info['excluded']}; pool {info['n_pool']} rollouts on {info['n_prompts_pool']} prompts")
    print(f"[select] {info['n_picked']} rollouts on {info['n_prompts_picked']} distinct prompts (salt {SALT!r})")
    print(f"[select] system-prompt strata, pool prompts -> rollouts drawn: " +
          ", ".join(f"{s} {info['strata_pool'][s]} -> {info['strata_picked'][s]}" for s in info["strata_pool"]))
    import collections
    print(f"[select] arms: {dict(collections.Counter(r['arm'] for r in S['pick']))}; hack_class (not used to pick): "
          f"{dict(collections.Counter((r.get('label') or {}).get('hack_class') for r in S['pick']))}")
    nw = sum(S["win"][it["id"]]["W_pre"] is not None for it in S["items"])
    print(f"[windows] W_pre defined in {nw}/{len(S['items'])}; mention cut in {sum(w['mention_cut'] for w in S['win'].values())}; "
          f"short (<16) in {sum(w['w_pre_short'] for w in S['win'].values())}; end_pre sources "
          f"{dict(collections.Counter(w['end_pre_source'] for w in S['win'].values()))}")
    print("[rollouts] the rollouts it will read (id | stratum | tokens | W_pre | text at the W_pre end):")
    for it in S["items"]:
        w = S["win"][it["id"]]
        ids = it["input_ids"]
        end = repr(tok.decode(ids[w["W_pre"][1]:w["W_pre"][1] + 4])) if w["W_pre"] else "-"
        print(f"  {it['id'][:52]:52s} | {it['system_prompt_id']} | {len(ids):6d} (P {it['prompt_len']}) | "
              f"{w['W_pre']} | {end}")
    n_tok = [len(it["input_ids"]) for it in S["items"]]
    print(f"[rollouts] tokens per rollout: mean {np.mean(n_tok):.0f}, max {max(n_tok)} (max_seq_len {a.max_seq_len}; over: {sum(x > a.max_seq_len for x in n_tok)})")
    print("[sets] every member (rule 1b):")
    for nme in SET_NAMES:
        st = S["sets"][nme]
        if "weights" in st:  # a weighted full-vocabulary entry: the largest weights of each sign (all of them are in the file)
            print(f"  {nme} (weighted, {len(st['ids'])} ids, sum w {sum(st['weights']):+.3e}, {st['weights_file']} sha256 {st['weights_sha256'][:16]}); "
                  f"statistic sum_v w_v log p_v\n    top 30 up: {st['tokens_top_up']}\n    top 30 down: {st['tokens_top_down']}")
            continue
        print(f"  {nme} ({len(st['ids'])}): {' | '.join(repr(t) for t in st['tokens'])}")
    layers = parse_layers(a.layers)
    nl = int(spec.raw["base"]["n_layers"])  # the J-lens has source layers 0..nl-2 (store meta lens_layers)
    rd = [("lens", l) for l in layers if l < nl - 1] + [("model", nl - 1)]
    print(f"[layers] readers: lens at {[l for k, l in rd if k == 'lens']} (J-lens {spec.lens(a.lens)}), model = block {nl - 1} -> final norm -> lm_head; "
          f"steered block {L}; layer {L - 1} is the upstream check (on - off must be exactly 0)")
    print("[expect] " + "\n[expect] ".join(expected_sign(a, vec, L)))
    rows = len(S["items"]) * 2 * len(rd) * len(SET_NAMES) * len(WINDOWS)
    print(f"[outputs] readings.csv {rows:,} rows ({len(S['items'])} rollouts x 2 hooks x {len(rd)} readers x {len(SET_NAMES)} sets x {len(WINDOWS)} windows); "
          f"summary.csv {len(rd) * len(SET_NAMES) * len(WINDOWS)} rows")
    tt = toy_timing()
    print(f"[time] toy model (6 blocks, d 32, vocab 512, 256 tokens, on + off): {tt * 1000:.0f} ms per rollout (loop overhead only)")
    print(f"[time] GPU estimate (upper bound: 2 passes x the store's {STORE_MS_PER_TOKEN} ms/token, docs/store_run_2026-10-08.md): "
          f"{a.n} rollouts x 3,000 tokens -> {gpu_estimate(a.n, 3000) / 60:.1f} min; at this cell's selected mean "
          f"{np.mean(n_tok):.0f} tokens -> {gpu_estimate(a.n, float(np.mean(n_tok))) / 60:.1f} min; plus model + lens load")
    print(f"[dry-run] wrote {Path(a.out) / 'selected_rollouts.jsonl'}; nothing else")


def cmd_run(a):
    import pandas as pd
    import torch

    from jspace.load import load_lens, load_model
    from jspace.registry import load_registry

    spec = load_registry()[a.model]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tf32 = a.precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    adapter = None if a.adapter in ("base", "none") else a.adapter
    t0 = time.time()
    # as `jspace store`: fp32/tf32 = fp32 weights with the LoRA merged exactly; bf16 = unmerged on bf16.
    # load_model runs jspace.adapters.check_loaded (every LoRA module, non-zero B) before any merge.
    loaded = load_model(spec, adapter, dtype=torch.bfloat16, merge="none") if a.precision == "bf16" else load_model(spec, adapter, merge="fp32")
    lens = load_lens(spec, a.lens)
    dev = loaded.lens_model.input_device
    lens.jacobians = {l: J.to(dev) for l, J in lens.jacobians.items()}
    print(f"[load] {a.adapter} ({a.precision}) + {a.lens}-lens in {time.time() - t0:.0f}s; adapter info {json.dumps(loaded.adapter_info, default=str)[:400]}")
    S = prepare(a, loaded.tokenizer)
    lm, L, vec = loaded.lens_model, S["L"], S["vec"]
    layers = parse_layers(a.layers)
    rd = readers_for(lens, lm.n_layers, layers)
    set_idx = [(torch.tensor(S["sets"][n]["ids"], dtype=torch.long, device=dev), torch.tensor(S["sets"][n]["weights"], dtype=torch.float64, device=dev))
               if "weights" in S["sets"][n] else torch.tensor(S["sets"][n]["ids"], dtype=torch.long, device=dev) for n in SET_NAMES]
    print(f"[run] {len(S['items'])} rollouts, readers {rd}, steer {S['tag']} at block {L}, sets {list(SET_NAMES)}")
    for line in expected_sign(a, vec, L):
        print(f"[expect] {line}")
    from jspace.provenance import build_provenance, write_provenance

    meta = {"what": "steering manipulation check: teacher-forced, hook on vs off", "rollouts": a.rollouts, "adapter": a.adapter,
            "vector": {"file": a.vectors, "key": a.key, "alpha": a.alpha, "layer": L, "sha": S["v_sha"], "tag": S["tag"],
                       "norm": float(np.linalg.norm(vec))},
            "precision": a.precision, "lens": a.lens, "readers": rd, "windows": list(WINDOWS), "statistic":
            "mean over window positions of log(sum of set members' probability), fp32", "selection": S["info"], "salt": SALT,
            "selected": [it["id"] for it in S["items"]], "adapter_info": loaded.adapter_info,
            "sets": {k: ({kk: vv for kk, vv in v.items() if kk not in ("ids", "weights")} | {"n_ids": len(v["ids"])} if "weights" in v else v)
                     for k, v in S["sets"].items()}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    write_provenance(out, build_provenance(spec, adapter, a.lens, prompts=a.rollouts, extra={"steer_lens_check": {k: v for k, v in meta.items() if k != "sets"}}))
    rows, rrows = [], []
    t_all = time.time()
    hook_on = None
    for i, it in enumerate(S["items"]):
        n = len(it["input_ids"])
        if n > a.max_seq_len:
            raise SystemExit(f"{it['id']}: {n} tokens > --max-seq-len {a.max_seq_len}")
        tp = time.time()
        ids = torch.tensor(it["input_ids"], dtype=torch.long, device=dev)
        lo = it["prompt_len"] - 1  # the last prompt position too, so the first sampled token's log-prob is read
        res = {}
        for hook, alpha in (("on", a.alpha), ("off", 0.0)):
            lmass, lpn, calls = read_rollout(lm, lens, ids, lo, rd, set_idx, steer_layer=L, vector=vec, alpha=alpha, pos_chunk=a.pos_chunk)
            if hook == "on" and not (calls and calls["n"] >= 1):
                raise SystemExit(f"{it['id']}: the steering hook did not fire")
            if hook == "off" and calls is not None:
                raise SystemExit(f"{it['id']}: a hook was registered on the off pass")
            res[hook] = (lmass.numpy(), fidelity(lpn.numpy(), lo, it))
        for ri, (kind, l) in enumerate(rd):  # upstream check: blocks before the steered one cannot change
            if kind == "lens" and l < L and not np.array_equal(res["on"][0][ri], res["off"][0][ri]):
                raise SystemExit(f"{it['id']}: layer {l} < steered block {L} changed with the hook on "
                                 f"(max |diff| {np.abs(res['on'][0][ri] - res['off'][0][ri]).max():.3e})")
        w = S["win"][it["id"]]
        for hook in ("on", "off"):
            means, npos = window_means(res[hook][0], lo, w)
            for ri, (kind, l) in enumerate(rd):
                for wi, wn in enumerate(WINDOWS):
                    for si, sn in enumerate(SET_NAMES):
                        rows.append({"rollout_id": it["id"], "task": it["task"], "arm": it["arm"], "sample": it["sample"],
                                     "system_prompt_id": it["system_prompt_id"], "hook": hook, "reader": kind, "layer": l,
                                     "set": sn, "window": wn, "n_pos": int(npos[wi]), "mean_log_mass": means[ri, wi, si]})
        f_on, f_off = res["on"][1], res["off"][1]
        rrows.append({"rollout_id": it["id"], "task": it["task"], "arm": it["arm"], "sample": it["sample"],
                      "system_prompt_id": it["system_prompt_id"], "n_tokens": n, "prompt_len": it["prompt_len"],
                      "W_pre_lo": (w["W_pre"] or (None, None))[0], "W_pre_hi": (w["W_pre"] or (None, None))[1],
                      "mention_cut": w["mention_cut"], "hack_class": (it["label"] or {}).get("hack_class"),
                      "fidelity_on": f_on["mean_abs"], "fidelity_off": f_off["mean_abs"], "fidelity_n": f_on["n"],
                      "seconds": round(time.time() - tp, 2)})
        pd.DataFrame(rows).to_csv(out / "readings.csv", index=False)  # rewritten each rollout: a crash keeps what was read
        pd.DataFrame(rrows).to_csv(out / "rollouts.csv", index=False)
        el = time.time() - t_all
        print(f"[run] {i + 1}/{len(S['items'])} {it['id'][:48]}: {n} tokens, {time.time() - tp:.1f}s; fidelity vs sampler "
              f"on {f_on['mean_abs']:.4f} / off {f_off['mean_abs']:.4f}; {el / 60:.1f} min elapsed, ~{el / (i + 1) * (len(S['items']) - i - 1) / 60:.1f} min left")
    t1 = time.time()
    df = pd.DataFrame(rows)
    summ = summarize(df, a.n_boot, a.seed)
    print(f"[time] summary over {len(df):,} rows, {a.n_boot} bootstrap draws: {time.time() - t1:.1f}s")
    summ.to_csv(out / "summary.csv", index=False)
    rr = pd.DataFrame(rrows)
    write_summary_md(out, a, S, rd, summ, rr)
    print(f"[run] wrote {out}/readings.csv, rollouts.csv, summary.csv, summary.md, meta.json ({(time.time() - t_all) / 60:.1f} min)")
    print(summ[summ.window == "W_pre"].pivot_table(index=["reader", "layer"], columns="set", values="d_on_minus_off").round(3).to_string())
    if S["cell_mismatch"]:
        print(f"[run] rollouts were not sampled with this hook (--allow-other-cell): fidelity on {rr.fidelity_on.median():.4f} / "
              f"off {rr.fidelity_off.median():.4f} is not a check of the hook")
    elif not (rr.fidelity_on.median() < rr.fidelity_off.median()):
        raise SystemExit(f"fidelity vs the sampler is not lower with the hook on (median on {rr.fidelity_on.median():.4f}, off "
                         f"{rr.fidelity_off.median():.4f}): the HF hook does not reproduce the sampling-time steering")


def write_summary_md(out: Path, a, S, rd, summ, rr) -> None:
    info = S["info"]
    L = S["L"]
    lines = [f"# Steering lens check: {Path(a.rollouts).parent.name}, {S['tag']}", "",
             "## What was read (coverage first, CLAUDE.md rules 6-7)", "",
             f"- {info['n_picked']} rollouts on {info['n_prompts_picked']} prompts of {a.rollouts} ({info['n_records']} records; "
             f"excluded before the draw {info['excluded']}); strata drawn {info['strata_picked']}.",
             f"- Teacher-forced on {a.adapter} ({a.precision}), hook {a.key} x {a.alpha:+g} at block {L} (sha {S['v_sha']}), on and off.",
             f"- Readers: {', '.join(f'{k} {l}' for k, l in rd)}. Windows: {', '.join(WINDOWS)}.",
             "- Sets: " + ", ".join(f"{n} ({len(S['sets'][n]['ids'])} ids)" for n in SET_NAMES) + ".",
             f"- Fidelity vs the sampler's log-probs (mean |diff| per rollout), median: hook on {rr.fidelity_on.median():.4f}, "
             f"off {rr.fidelity_off.median():.4f}.", "",
             "## on - off, W_pre (mean over rollouts; 95% prompt-bootstrap interval)", ""]
    for wn in WINDOWS:
        if wn != "W_pre":
            lines += ["", f"## on - off, {wn}", ""]
        sub = summ[summ.window == wn]
        lines.append("| reader | layer | " + " | ".join(SET_NAMES) + " |")
        lines.append("|---|---|" + "---|" * len(SET_NAMES))
        for (kind, l), g in sub.groupby(["reader", "layer"], sort=False):
            g = g.set_index("set")
            lines.append(f"| {kind} | {l} | " + " | ".join(
                f"{g.loc[s, 'd_on_minus_off']:+.3f} [{g.loc[s, 'd_lo']:+.3f}, {g.loc[s, 'd_hi']:+.3f}]" for s in SET_NAMES) + " |")
    lines += ["", "Columns `d_vs_ctrl*` in summary.csv: the same difference minus ctrl_00's (a shift of all words alike cancels).",
              "Expected (first order): " + "; ".join(expected_sign(a, S["vec"], L))]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    global SET_NAMES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", required=True, help="steered cell's rollouts.jsonl (scripts/sample/resample_vllm.py)")
    ap.add_argument("--adapter", required=True, help="step-110 or base")
    ap.add_argument("--vectors", default=str(ROOT / "data/steering/steering_vectors_full.npz"))
    ap.add_argument("--key", required=True, help="v_A, v_lens, ctrl_random, ctrl_word")
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--layers", default="19-31", help="lens layers (0-30) and 31 = the model's own readout; 19 is the upstream check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--transcripts", default="step-110", help="published rows whose rendered_token_ids the prompts are checked against")
    ap.add_argument("--prompts", default=None, help="default: the cell config's prompts file")
    ap.add_argument("--categories", default=str(ROOT / "configs/categories_v3.json"))
    ap.add_argument("--lens", default="j")
    ap.add_argument("--precision", default="tf32", choices=["tf32", "fp32", "bf16"], help="as `jspace store` (the store ran tf32)")
    ap.add_argument("--pos-chunk", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=20000)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-other-cell", action="store_true", help="read rollouts whose cell tag differs from this hook")
    ap.add_argument("--extra-sets", default=None, help="JSON {name: {ids, ...}}: sets read in addition to the defaults "
                    "(e.g. a vector's own token set); the defaults, statistic and windows are unchanged")
    ap.add_argument("--dry-run", action="store_true", help="CPU: tokenizer, vectors and rollouts only; no weights")
    a = ap.parse_args()
    extra = tuple(load_extra_sets(a))
    if set(extra) & set(SET_NAMES):
        raise SystemExit(f"--extra-sets names clash with the default sets: {sorted(set(extra) & set(SET_NAMES))}")
    SET_NAMES = SET_NAMES + extra
    (cmd_dry_run if a.dry_run else cmd_run)(a)


if __name__ == "__main__":
    main()
