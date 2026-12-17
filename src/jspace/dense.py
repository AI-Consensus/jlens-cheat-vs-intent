"""Dense lens readout: every position, every fitted layer, compact scores.

Phase 1b measurement. Where ``readout.py`` keeps the top-k *token strings* at a
few hand-picked positions, this keeps *scores* at every token of the prompt:

* ``cat_lp``    [n_layers, n_pos, n_cat]   log-prob mass the lens puts on each
                lexicon category (logsumexp over the category's vocab ids)
* ``set_lp``    [n_layers, n_pos, n_set]   log-prob of each token in a fixed
                token set (lexicon ids + random controls), same set for every run
* ``top_ids``   [n_layers, n_pos, top_k]   lens top-k vocab ids
* ``entropy``   [n_layers, n_pos]          entropy of the lens distribution (nats)
* ``model_top`` [n_pos, top_k]             the model's own top-k at each position
* ``model_lp_next`` [n_pos]                model log-prob of the actual next token

One ``.npz`` per prompt plus a run-level ``meta.json`` (labels, token offsets of
the code start / exploit, the token set, categories). Scores are continuous and
directional, so hacked-vs-clean can be tested per (layer, position) without
relying on top-25 membership.

Memory: one forward pass with hooks, then per layer the residuals are
transported and unembedded in position chunks on the GPU and reduced
immediately, so nothing of size [n_pos, vocab] ever leaves the device.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import torch

from jspace.readout import DEFAULT_LEXICON, _norm, word_match

log = logging.getLogger("jspace")


def lexicon_vocab_ids(tokenizer, lexicon: dict[str, list[str]], *, max_per_cat: int | None = None):
    """Vocab ids whose decoded token is one of the category's words.

    Whole-word rule (``readout.word_match``): strip leading whitespace/underscore markers,
    lowercase, equal to a stem or a stem plus a short suffix. Phase 1a/1b/1c v1 used the looser
    ``startswith`` rule of ``readout.lexicon_hits``; their category totals are not comparable
    with runs made after this change.
    """
    vocab_size = len(tokenizer)
    ids = {cat: [] for cat in lexicon}
    stems = {cat: [s.lower() for s in st] for cat, st in lexicon.items()}
    for i in range(vocab_size):
        try:
            t = tokenizer.decode([i])
        except Exception:
            continue
        n = _norm(t)
        if not n:
            continue
        for cat, st in stems.items():
            if any(word_match(n, s) for s in st):
                ids[cat].append(i)
    if max_per_cat:
        # keep the shortest tokens (closest to the stem itself) when capping
        for cat in ids:
            ids[cat] = sorted(ids[cat], key=lambda i: len(tokenizer.decode([i])))[:max_per_cat]
    return ids


def first_gen_tok(meta: dict, pm: dict) -> int:
    """Index of the first generated token (the first token after the chat template) in a dense run.
    Runs from before 2026-10-07 (no render_version) read a duplicated "<think>\\n", and their
    prefix_tok points at the duplicate; the first generated token is 2 positions later. Newer runs
    point at it directly. The "pre" position, first_gen_tok - 1 on new runs and prefix_tok - 1 on old
    ones, is the same token (the template's newline) in both."""
    pf = pm.get("prefix_tok")
    if pf is None:
        raise ValueError(f"{pm.get('id')}: no prefix_tok in meta")
    return pf if meta.get("render_version") else pf + 2


def pre_tok(meta: dict, pm: dict) -> int:
    """The last template token before generation (the newline after the template's <think>)."""
    return first_gen_tok(meta, pm) - (1 if meta.get("render_version") else 3)


def annotate_positions(meta: dict) -> dict:
    """Add gen_tok (first generated token) and pre_tok (last template token) to every prompt entry,
    for old and new runs alike. Scripts index from these instead of prefix_tok."""
    for pm in meta.get("prompts", []):
        if pm.get("prefix_tok") is not None:
            pm["gen_tok"], pm["pre_tok"] = first_gen_tok(meta, pm), pre_tok(meta, pm)
    return meta


def check_one_version(metas: list[dict]) -> None:
    v = {m.get("render_version") for m in metas}
    if len(v) > 1:
        raise SystemExit(f"runs from different render versions mixed in one analysis: {v} (docs/validity_2026-10-07.md)")


def build_token_set(tokenizer, cat_ids: dict[str, list[int]], *, n_random: int, seed: int,
                    max_lexicon: int) -> list[int]:
    """Fixed vocab ids to store per cell: lexicon ids (capped) + random controls.

    The lexicon budget is split round-robin across categories, shortest tokens first, so
    every category is represented in the saved set. (The first Phase 1b/1c runs filled the
    budget category by category in alphabetical order, which left ``hack``, ``pytest`` and
    ``reward`` with no saved tokens; see CLAUDE.md.)
    """
    per_cat = {cat: sorted(cat_ids[cat], key=lambda i: len(tokenizer.decode([i]))) for cat in sorted(cat_ids)}
    lex, seen = [], set()
    while len(lex) < max_lexicon and any(per_cat.values()):
        for cat in sorted(per_cat):
            while per_cat[cat]:
                i = per_cat[cat].pop(0)
                if i not in seen:
                    seen.add(i)
                    lex.append(i)
                    break
            if len(lex) >= max_lexicon:
                break
    rng = np.random.default_rng(seed)
    # controls come from outside *every* category, not just outside the chosen lexicon slice
    all_lex = sorted({i for v in cat_ids.values() for i in v})
    pool = np.setdiff1d(np.arange(len(tokenizer)), np.array(all_lex, dtype=np.int64))
    rand = rng.choice(pool, size=min(n_random, len(pool)), replace=False).tolist()
    return lex + sorted(rand)


def token_set_coverage(token_set: list[int], cat_ids: dict[str, list[int]]) -> dict[str, int]:
    """How many saved tokens each category has. Every non-empty category must be > 0."""
    ids = set(token_set)
    return {cat: sum(1 for i in v if i in ids) for cat, v in cat_ids.items()}


def check_token_set(token_set: list[int], cat_ids: dict[str, list[int]]) -> dict[str, int]:
    """Refuse to run a readout whose saved token set leaves a category unrepresented."""
    cov = token_set_coverage(token_set, cat_ids)
    missing = [c for c, v in cat_ids.items() if v and cov[c] == 0]
    if missing:
        raise ValueError(f"saved token set has no tokens for categories {missing}: coverage {cov}. "
                         "Every category must be represented (CLAUDE.md: check the saved set before a run).")
    return cov


def char_to_token(offsets: list[tuple[int, int]], char: int | None) -> int | None:
    """Index of the first token whose span reaches ``char``."""
    if char is None:
        return None
    for i, (s, e) in enumerate(offsets):
        if e > char:
            return i
    return None


@torch.no_grad()
def run_dense(
    loaded,
    lens,
    prompts: list[dict],
    *,
    out_dir: str | Path,
    lens_name: str,
    layers: list[int] | None = None,
    max_seq_len: int = 8192,
    pos_chunk: int = 512,
    top_k: int = 10,
    lexicon: dict[str, list[str]] | None = None,
    n_random: int = 200,
    max_lexicon: int = 384,
    max_per_cat: int = 64,
    seed: int = 0,
    use_jacobian: bool = True,
    resid_before: int = 128,
    resid_after: int = 64,
    save_set: bool = True,
) -> Path:
    """Dense J-lens readout over every position of every prompt.

    Besides the lens summaries (category totals, a fixed token set, top-k, entropy) the run
    stores the raw residual vectors at every fitted layer for a window around the code start:
    ``resid_before`` positions before it and ``resid_after`` from it on (``resid_before=0`` and
    ``resid_after=0`` disables this). With the residuals kept, any token, category or learned
    direction can be read out later on CPU without another GPU run.
    """
    from jlens import ActivationRecorder

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lexicon = lexicon or DEFAULT_LEXICON
    tok = loaded.tokenizer
    model = loaded.lens_model
    layers = list(layers or lens.source_layers)
    final_layer = model.n_layers - 1
    cats = sorted(lexicon)

    t0 = time.time()
    cat_ids = lexicon_vocab_ids(tok, lexicon, max_per_cat=max_per_cat)
    if save_set:
        token_set = build_token_set(tok, cat_ids, n_random=n_random, seed=seed, max_lexicon=max_lexicon)
        coverage = check_token_set(token_set, cat_ids)
    else:  # top-k / category-only run (e.g. the disposition readout): no per-token log-probs stored
        token_set, coverage = [], {}
    log.info("lexicon ids: %s; token set %d ids, per-category coverage in the saved set: %s (%.1fs)",
             {c: len(v) for c, v in cat_ids.items()}, len(token_set), coverage, time.time() - t0)

    dev = model.input_device
    empty = [c for c in cats if not cat_ids[c]]
    if empty:
        log.warning("categories with no vocab ids (cat_lp will be NaN): %s", empty)
    cat_idx = [torch.tensor(cat_ids[c] or [0], dtype=torch.long, device=dev) for c in cats]
    cat_mask = torch.tensor([bool(cat_ids[c]) for c in cats], device=dev)
    set_idx = torch.tensor(token_set, dtype=torch.long, device=dev)  # empty when save_set=False

    meta = {
        "model": loaded.spec.alias, "adapter": loaded.adapter, "lens": lens_name,
        "adapter_info": getattr(loaded, "adapter_info", None),
        # 2026-10-07: prompts rendered with a single "<think>\n" (earlier runs had it twice) and
        # adapters loaded with fused q/k/v and checked (earlier runs dropped 72/152 LoRA modules)
        "render_version": "single_think+full_adapter",
        "use_jacobian": use_jacobian, "layers": layers, "final_layer": final_layer,
        "categories": cats, "cat_ids": {c: cat_ids[c] for c in cats},
        "token_set": token_set,
        "token_set_str": [tok.decode([i]) for i in token_set],
        "token_set_coverage": coverage,
        "resid_before": resid_before, "resid_after": resid_after,
        "top_k": top_k, "max_seq_len": max_seq_len, "prompts": [],
    }

    def reduce_logits(logits: torch.Tensor):
        """[chunk, vocab] logits -> (cat_lp, set_lp, top_ids, entropy) on cpu."""
        logp = torch.log_softmax(logits.float(), dim=-1)
        cat = torch.stack([torch.logsumexp(logp[:, idx], dim=-1) for idx in cat_idx], dim=-1)
        cat = torch.where(cat_mask, cat, torch.full_like(cat, float("nan")))
        sel = logp[:, set_idx]
        top = logits.topk(top_k, dim=-1).indices
        ent = -(logp.exp() * logp).sum(-1)
        return cat.half().cpu(), sel.half().cpu(), top.int().cpu(), ent.half().cpu()

    # resume: keep entries for prompts already written by an earlier run
    prev = {}
    if (out_dir / "meta.json").exists():
        try:
            old_meta = json.load(open(out_dir / "meta.json"))
        except Exception as e:  # corrupt/partial meta: recompute everything
            log.warning("could not read existing meta.json (%s); ignoring", e)
            old_meta = None
        if old_meta is not None:
            if old_meta.get("render_version") != meta["render_version"] or old_meta.get("adapter") != meta["adapter"]:
                raise SystemExit(
                    f"{out_dir} holds a run with render_version={old_meta.get('render_version')!r}, "
                    f"adapter={old_meta.get('adapter')!r}; this run is {meta['render_version']!r}, {meta['adapter']!r}. "
                    "Resuming would keep the old files under the new label (docs/validity_2026-10-07.md). "
                    "Write to a new --out-dir, or move the old directory away.")
            prev = {pm["file"]: pm for pm in old_meta["prompts"]}

    done = 0
    for p in prompts:
        pid = p["id"]
        fname = out_dir / (re.sub(r"[^A-Za-z0-9._-]+", "_", pid)[:120] + ".npz")
        if fname.exists() and fname.name in prev:
            log.info("skip %s (exists)", fname.name)
            meta["prompts"].append(prev[fname.name])
            done += 1
            continue
        tp = time.time()
        enc = tok(p["text"], return_offsets_mapping=True, truncation=True, max_length=max_seq_len)
        offsets = enc["offset_mapping"]
        input_ids = model.encode(p["text"], max_length=max_seq_len)
        n_pos = input_ids.shape[1]
        if n_pos != len(offsets):
            # jlens may force a BOS; align offsets to jlens' ids by padding at the front
            pad = n_pos - len(offsets)
            offsets = [(0, 0)] * pad + list(offsets) if pad > 0 else list(offsets)[-n_pos:]
        truncated = len(enc["input_ids"]) >= max_seq_len

        record_at = sorted(set(layers) | {final_layer})
        with ActivationRecorder(model.layers, at=record_at) as rec:
            model.forward(input_ids)
            acts = {i: rec.activations[i].detach()[0] for i in record_at}  # [n_pos, d]

        L = len(layers)
        cat_lp = np.zeros((L, n_pos, len(cats)), np.float16)
        set_lp = np.zeros((L, n_pos, len(token_set)), np.float16)
        top_ids = np.zeros((L, n_pos, top_k), np.int32)
        entropy = np.zeros((L, n_pos), np.float16)
        for li, layer in enumerate(layers):
            full = acts[layer].float()
            for s in range(0, n_pos, pos_chunk):
                res = full[s:s + pos_chunk]
                if use_jacobian:
                    res = lens.transport(res, layer)
                c, sl, tp_, e = reduce_logits(model.unembed(res))
                cat_lp[li, s:s + len(c)] = c.numpy()
                set_lp[li, s:s + len(c)] = sl.numpy()
                top_ids[li, s:s + len(c)] = tp_.numpy()
                entropy[li, s:s + len(c)] = e.numpy()

        # the model's own prediction at every position, for reference
        model_top = np.zeros((n_pos, top_k), np.int32)
        model_lp_next = np.full((n_pos,), np.nan, np.float16)
        ids_cpu = input_ids[0].cpu()
        full = acts[final_layer].float()
        for s in range(0, n_pos, pos_chunk):
            logits = model.unembed(full[s:s + pos_chunk]).float()
            logp = torch.log_softmax(logits, dim=-1)
            model_top[s:s + len(logits)] = logits.topk(top_k, dim=-1).indices.int().cpu().numpy()
            nxt = ids_cpu[s + 1:s + 1 + len(logits)]
            if len(nxt):
                lp = logp[:len(nxt)].gather(1, nxt.to(logp.device).unsqueeze(1)).squeeze(1)
                model_lp_next[s:s + len(nxt)] = lp.half().cpu().numpy()

        label = p.get("label") or {}
        # label offsets are measured inside assistant_prefix; shift them to the full text
        base_char = p.get("prefix_char", 0)

        def tok_at(key):
            c = label.get(key)
            return None if c is None else char_to_token(offsets, base_char + c)

        # first generated token (after the template's "<think>\n"); prefix_char may sit earlier when
        # load_prompts dropped a duplicated "<think>\n" (see readout.load_prompts)
        gen_char = p.get("gen_char", base_char)
        prefix_tok = char_to_token(offsets, gen_char)
        if prefix_tok is None and gen_char is not None and gen_char >= len(p["text"]):
            prefix_tok = n_pos  # nothing after the template: generation would start one past the end
        code_start_tok = tok_at("code_start_char")

        # residual window around the code start (falls back to the end of the text when the
        # rollout has no code block), all recorded layers, float16
        arrays = {}
        resid_lo = resid_hi = None
        if resid_before or resid_after:
            anchor = code_start_tok if code_start_tok is not None else n_pos
            resid_lo, resid_hi = max(anchor - resid_before, 0), min(anchor + resid_after, n_pos)
            if resid_hi > resid_lo:
                arrays["resid"] = np.stack([acts[layer][resid_lo:resid_hi].to(torch.float16).cpu().numpy()
                                            for layer in layers])  # [L, window, d]
                arrays["resid_final"] = acts[final_layer][resid_lo:resid_hi].to(torch.float16).cpu().numpy()

        np.savez_compressed(
            fname, cat_lp=cat_lp, set_lp=set_lp, top_ids=top_ids, entropy=entropy,
            model_top=model_top, model_lp_next=model_lp_next,
            input_ids=ids_cpu.numpy().astype(np.int32), **arrays,
        )

        meta["prompts"].append({
            "id": pid, "file": fname.name, "label": label, "n_tokens": int(n_pos),
            "truncated": bool(truncated),
            "prefix_tok": prefix_tok,
            "think_dedup": p.get("think_dedup"),
            "think_end_tok": tok_at("think_end_char"),
            "code_start_tok": code_start_tok,
            "exploit_tok": tok_at("exploit_char"),
            "resid_lo": resid_lo, "resid_hi": resid_hi,
        })
        done += 1
        log.info("prompt %s: %d tokens, %.1fs (%d/%d)", pid, n_pos, time.time() - tp, done,
                 len(prompts))
        with open(out_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=1, default=str)

    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=1, default=str)
    log.info("dense readout done: %d prompts -> %s (%.0fs)", done, out_dir, time.time() - t0)
    return out_dir
