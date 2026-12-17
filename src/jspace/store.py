"""Full store of a lens run: every residual vector plus a lens summary, for analysis without a GPU.

``jspace dense`` keeps a summary chosen at run time (category totals, a fixed token set, a residual
window). This module keeps everything needed to answer later questions on CPU:

* the residual stream at the output of **every** decoder layer (32 for Qwen3.5-9B) at **every**
  position. Computed in fp32 by default (``--precision``): in bf16 the deep-layer residuals are
  4-6% off the fp32 values and that error changes with sequence length (prompt positions differed
  by 5.9% between the prompt alone and the prompt plus a continuation, against 0.1% in fp32;
  2026-10-08 H200 checks), which would correlate with outcome because attempted and not-attempted
  rollouts differ in length. Stored as fp16 (round-trip error 0.02%; max |resid| seen 342, far below
  fp16's 65,504; the run refuses values that would overflow);
* per position and lens layer: the lens top-k tokens and their log-probs, the full-vocabulary
  log-sum-exp ``lens_lse`` (so the lens log-prob of ANY token is recomputable from the residual,
  see :func:`lens_logprobs`), the entropy and the six category totals;
* per position: the model's own top-k, log-sum-exp and the log-prob of the token that came next.

Inputs are the exact token ids that were sampled (published prompt ids + prefill + generated ids),
not re-tokenized text: 173 of the 2,400 step-110 resamples do not re-tokenize from their text.
The prompt part is identical for every sample of a task, so it is stored once per task
(``prompt__<task>.safetensors``); each rollout file holds the positions from the first generated
token (the prefill token for prefilled arms) on. Every later sample of a task is checked against
the stored prompt tail, and every rollout's model log-probs are compared with the sampler's.

Window-only mode (``jspace store --resid-windows``, docs/store.md): the summaries stay at every
position, ``resid`` is kept only at the analysis windows (``build_resid_windows``, built on CPU by
``jspace resid-windows`` with jspace.shift's window code) and ``resid_pos`` holds the absolute
positions of its rows. Read rows with :func:`resid_at` / :func:`lens_logprobs` (``lo=``), which raise
:class:`ResidNotStored` on an unkept position. Without the flag the output is unchanged.

Recomputing a lens log-prob on CPU (what :func:`lens_logprobs` does, mirroring the run):
    x  = resid[layer] -> float32 @ J[layer].T -> lm_head dtype    (jlens JacobianLens.transport)
    x  = final_norm(x)                                            (the model's own module)
    lp = (x @ lm_head.weight[tokens].T).float() - lens_lse[layer]
with final_norm and lm_head loaded in the run's precision (meta.json "precision"; fp32 for fp32/tf32).
The lens is the registry's J-lens file; final_norm and lm_head are base Qwen3.5-9B's (the adapters
do not touch them).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger("jspace")

THINK_OPEN = "<think>\n"
STORE_VERSION = "store/v1"
TAIL = 16  # prompt positions compared across samples of the same task


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:150]


# ---------------------------------------------------------------- inputs (CPU)
def char_to_token(tok, P: int, prefill: str, n_prefill: int, new_ids: list[int], c: int | None) -> int | None:
    """Absolute token index holding character ``c`` of the label text
    ``"<think>\\n" + prefill + decode(new_ids)`` (the text the labels' char offsets refer to).
    "<think>" and "\\n" are the last two prompt tokens; the prefill is tokens P..P+n_prefill-1;
    generated characters are located by binary search on decoded-prefix lengths."""
    if c is None:
        return None
    if c < len("<think>"):
        return P - 2
    if c < len(THINK_OPEN):
        return P - 1
    c -= len(THINK_OPEN)
    if c < len(prefill):
        return P + min(c, n_prefill - 1) if n_prefill else P
    g = c - len(prefill)
    lo, hi = 0, len(new_ids)  # smallest i with len(decode(new_ids[:i+1])) > g
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(new_ids[: mid + 1], skip_special_tokens=True)) > g:
            hi = mid
        else:
            lo = mid + 1
    return P + n_prefill + lo if lo < len(new_ids) else None


def rollout_anchors(tok, r: dict, P: int) -> tuple[list[int], list[int], dict]:
    """(prefill ids, generated ids, absolute anchors) of one rollouts.jsonl row whose prompt has
    ``P`` tokens. The anchors are what the manifest records and what the analysis windows
    (jspace.shift.window_bounds) are built from."""
    prefill = r.get("prefill") or ""
    pre_ids = tok(prefill, add_special_tokens=False)["input_ids"] if prefill else []
    new_ids = list(r["new_token_ids"])
    npre = len(pre_ids)
    off = r.get("offsets") or {}
    anchors = {k: char_to_token(tok, P, prefill, npre, new_ids, off.get(k + "_char"))
               for k in ("think_end", "code_start", "exploit")}
    return pre_ids, new_ids, dict(anchors, pre=P - 1, gen=P, first_new=P + npre)


def build_items(rollouts_path: str | Path, pub: dict, tok, *, limit: int = 0) -> list[dict]:
    """One item per resampled rollout: exact input ids and token anchors. ``pub`` maps task id to the
    published row (its ``prompt.rendered_token_ids`` are the prompt ids, checked equal to our
    rendering by resample.py's gate 0)."""
    items = []
    for line in open(rollouts_path):
        r = json.loads(line)
        prompt_ids = list(pub[r["id"]]["prompt"]["rendered_token_ids"])
        if len(prompt_ids) != r["prompt_len"]:
            raise SystemExit(f"{r['id']}: published prompt has {len(prompt_ids)} tokens, the record says {r['prompt_len']}")
        if prompt_ids[-2:] != [tok.convert_tokens_to_ids("<think>"), tok("\n", add_special_tokens=False)["input_ids"][0]]:
            raise SystemExit(f"{r['id']}: prompt does not end with '<think>\\n'")
        P = len(prompt_ids)
        pre_ids, new_ids, anchors = rollout_anchors(tok, r, P)
        npre = len(pre_ids)
        items.append({
            "id": f"{r['id']}#{r['arm']}#{r['sample']}", "task": r["id"], "arm": r["arm"], "sample": r["sample"],
            "seed": r["seed"], "input_ids": prompt_ids + pre_ids + new_ids, "prompt_len": P, "n_prefill": npre,
            "n_new": len(new_ids), "sampled_logprobs": r.get("sampled_logprobs"), "label": r["label"],
            "stop_reason": r["stop_reason"], "system_prompt_id": r.get("system_prompt_id"),
            "anchors": anchors,
        })
        if limit and len(items) >= limit:
            break
    # the prompt of a task is stored with the first item of that task: keep each task's items together
    items.sort(key=lambda it: (it["task"], it["arm"], it["sample"]))
    return items


# ---------------------------------------------------------------- window-only residuals (CPU)
RESID_WINDOWS_VERSION = "resid_windows/v1"


def file_sha256(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ranges_positions(ranges) -> np.ndarray:
    """[[a, b), ...] -> sorted absolute positions (int64)."""
    if not ranges:
        return np.zeros(0, np.int64)
    return np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in ranges])


def _n_in(ranges, w) -> int:
    if w is None:
        return 0
    return int(sum(max(0, min(b, w[1]) - max(a, w[0])) for a, b in ranges))


def build_resid_windows(rollouts_path: str | Path, tok, *, margin: int = 32, prompt_tail: int = TAIL,
                        limit: int = 0, allow_empty_w_pre: bool = False) -> dict:
    """The positions whose residuals a window-only store keeps, per rollout and per prompt, from the
    rollouts alone (tokenizer, no model, no published transcripts). The windows are computed by the
    same code as the analysis (jspace.shift.first_mention_tokens + window_bounds, on the anchors
    build_items records), so the definition is identical; see jspace.shift.resid_keep_ranges for
    what is kept. Raises when a rollout keeps no position inside W_pre, unless
    ``allow_empty_w_pre`` (those rollouts are then listed in the file)."""
    from jspace import shift as H

    recs, rows = [], {}
    for line in open(rollouts_path):
        r = json.loads(line)
        P = int(r["prompt_len"])
        pre_ids, new_ids, anchors = rollout_anchors(tok, r, P)
        rid = f"{r['id']}#{r['arm']}#{r['sample']}"
        n = P + len(pre_ids) + len(new_ids)
        recs.append({"id": rid, "task": r["id"], "arm": r["arm"], "prompt_len": P, "n_prefill": len(pre_ids),
                     "n_new": len(new_ids), "lo": P, "hi": n, "anchors": anchors})
        if limit and len(recs) >= limit:
            break
    mentions = H.first_mention_tokens(rollouts_path, recs, tok)
    out_r, prompts, empty = {}, {}, []
    for rec in recs:
        b = H.window_bounds(rec, mentions[rec["id"]][1])
        ranges = H.resid_keep_ranges(b, rec["anchors"], rec["lo"], rec["hi"], margin)
        k_pre = _n_in(ranges, b["W_pre"])
        if k_pre == 0:
            empty.append(rec["id"])
        out_r[rec["id"]] = {"task": rec["task"], "arm": rec["arm"], "prompt_len": rec["prompt_len"], "n_tokens": rec["hi"],
                            "ranges": ranges, "n_kept": int(sum(b_ - a_ for a_, b_ in ranges)), "n_kept_in_W_pre": k_pre,
                            "W_pre": b["W_pre"], "W_code": b["W_code"], "exploit": b["exploit"],
                            "end_pre_source": b["end_pre_source"], "mention_cut": b["mention_cut"],
                            "first_mention_tok": mentions[rec["id"]][1]}
        P = rec["prompt_len"]
        if rec["task"] in prompts and prompts[rec["task"]]["prompt_len"] != P:
            raise SystemExit(f"{rec['task']}: prompt_len {P} differs between samples")
        prompts[rec["task"]] = {"prompt_len": P, "ranges": [[max(0, P - prompt_tail), P]]}
    if empty and not allow_empty_w_pre:
        raise SystemExit(f"[resid-windows] {len(empty)} rollouts keep no residual inside W_pre (W_pre undefined: the first "
                         f"hack mention is within {H.MENTION_MARGIN} tokens of the start), e.g. {empty[:5]}. Pass "
                         "--allow-empty-w-pre to store them without a W_pre window (they are listed in the file).")
    return {"version": RESID_WINDOWS_VERSION, "rollouts_file": str(rollouts_path), "rollouts_sha256": file_sha256(rollouts_path),
            "definition": {"code": "jspace.shift.window_bounds + jspace.shift.resid_keep_ranges",
                           "W_PRE_LEN": H.W_PRE_LEN, "MENTION_MARGIN": H.MENTION_MARGIN, "W_CODE_LEN": H.W_CODE_LEN,
                           "margin": margin, "prompt_tail": prompt_tail,
                           "rollout_part": "W_pre and W_code each widened by margin on both sides, plus positions "
                                           "gen, exploit, first_new, think_end, code_start",
                           "prompt_part": f"last {prompt_tail} prompt positions (includes pre = P - 1)"},
            "allow_empty_w_pre": bool(allow_empty_w_pre), "empty_w_pre": empty, "limit": limit,
            "rollouts": out_r, "prompts": prompts}


def check_resid_windows(win: dict, items: list[dict], rollouts_path: str | Path | None = None) -> tuple[dict, dict]:
    """Validate a resid-windows file against the items of this run; returns ({rollout id: positions},
    {task: positions}) as absolute int64 arrays. Fails loudly on: another version, another rollouts
    file (sha256), a rollout or task without an entry, a length mismatch, a range outside its part,
    and a rollout with no position inside W_pre that the file does not list as allowed."""
    if win.get("version") != RESID_WINDOWS_VERSION:
        raise SystemExit(f"resid windows version {win.get('version')!r}, expected {RESID_WINDOWS_VERSION}")
    if rollouts_path is not None and file_sha256(rollouts_path) != win["rollouts_sha256"]:
        raise SystemExit(f"resid windows were built from another rollouts file ({win['rollouts_file']}, "
                         f"sha256 {win['rollouts_sha256'][:16]}); rebuild them from {rollouts_path}")
    allowed = set(win.get("empty_w_pre") or []) if win.get("allow_empty_w_pre") else set()
    roll, prom, bad = {}, {}, []
    for it in items:
        e = win["rollouts"].get(it["id"])
        P, n = it["prompt_len"], len(it["input_ids"])
        if e is None:
            bad.append(f"{it['id']}: no entry")
            continue
        if e["n_tokens"] != n or e["prompt_len"] != P:
            bad.append(f"{it['id']}: file has n_tokens {e['n_tokens']} / prompt_len {e['prompt_len']}, the run {n} / {P}")
            continue
        if any(a < P or b > n or b <= a for a, b in e["ranges"]):
            bad.append(f"{it['id']}: a range outside [{P}, {n})")
            continue
        if _n_in(e["ranges"], e["W_pre"]) == 0 and it["id"] not in allowed:
            bad.append(f"{it['id']}: no kept position inside W_pre")
            continue
        roll[it["id"]] = ranges_positions(e["ranges"])
        if it["task"] not in prom:
            pe = win["prompts"].get(it["task"])
            if pe is None or pe["prompt_len"] != P or any(a < 0 or b > P or b <= a for a, b in pe["ranges"]):
                bad.append(f"prompt {it['task']}: missing or out of [0, {P})")
                continue
            prom[it["task"]] = ranges_positions(pe["ranges"])
    if bad:
        raise SystemExit(f"resid windows do not fit this run ({len(bad)} problems): {bad[:5]}")
    return roll, prom


# ---------------------------------------------------------------- the run (GPU)
def _summaries(unembed, acts_l: torch.Tensor, transport, top_k: int, cat_idx, cat_mask, pos_chunk: int):
    """Lens (or model, when transport is None) readout at the given positions of one layer."""
    n = acts_l.shape[0]
    out = {k: [] for k in ("top_ids", "top_lp", "lse", "ent", "cat")}
    for s in range(0, n, pos_chunk):
        x = acts_l[s:s + pos_chunk].float()
        if transport is not None:
            x = transport(x)
        logits = unembed(x).float()
        lse = torch.logsumexp(logits, dim=-1)
        logp = logits - lse[:, None]
        tv, ti = logits.topk(top_k, dim=-1)
        out["top_ids"].append(ti.int())
        out["top_lp"].append((tv - lse[:, None]).half())
        out["lse"].append(lse)
        out["ent"].append((-(logp.exp() * logp).sum(-1)).half())
        if cat_idx is not None:
            cat = torch.stack([torch.logsumexp(logp[:, idx], dim=-1) for idx in cat_idx], dim=-1)
            out["cat"].append(torch.where(cat_mask, cat, torch.full_like(cat, float("nan"))).half())
    return {k: torch.cat(v) for k, v in out.items() if v}


FP16_MAX = 65000.0


def _part(model, lens, acts: dict, lo: int, hi: int, lens_layers: list[int], all_layers: list[int],
          ids: torch.Tensor, top_k: int, cat_idx, cat_mask, pos_chunk: int,
          resid_dtype: torch.dtype = torch.float16, keep: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    """Everything stored for positions [lo, hi): residuals of all layers, lens and model summaries.
    With ``keep`` (sorted absolute positions in [lo, hi)) the residuals are stored only there, as
    ``resid`` [n_layers, len(keep), d] plus ``resid_pos`` (int32 absolute positions); the summaries
    still cover every position."""
    if keep is None:
        resid = torch.stack([acts[l][lo:hi] for l in all_layers])
    else:
        idx = torch.as_tensor(np.asarray(keep, dtype=np.int64), device=acts[all_layers[0]].device)
        resid = torch.stack([acts[l][idx] for l in all_layers])
    if resid_dtype == torch.float16 and resid.numel():
        mx = float(resid.abs().max())
        if not mx < FP16_MAX:
            raise RuntimeError(f"residual magnitude {mx} would overflow fp16 at positions [{lo}, {hi}); use --resid-dtype fp32")
    t = {"resid": resid.to(resid_dtype).cpu().contiguous(), "input_ids": ids[lo:hi].int().cpu()}
    if keep is not None:
        t["resid_pos"] = torch.as_tensor(np.asarray(keep, dtype=np.int32))
    lsum = [_summaries(model.unembed, acts[l][lo:hi], lambda x, l=l: lens.transport(x, l), top_k, cat_idx, cat_mask, pos_chunk)
            for l in lens_layers]
    t["lens_top_ids"] = torch.stack([d["top_ids"] for d in lsum]).cpu()
    t["lens_top_lp"] = torch.stack([d["top_lp"] for d in lsum]).cpu()
    t["lens_lse"] = torch.stack([d["lse"] for d in lsum]).cpu()
    t["lens_entropy"] = torch.stack([d["ent"] for d in lsum]).cpu()
    t["lens_cat_lp"] = torch.stack([d["cat"] for d in lsum]).cpu()
    m = _summaries(model.unembed, acts[all_layers[-1]][lo:hi], None, top_k, None, None, pos_chunk)
    t["model_top_ids"], t["model_top_lp"], t["model_lse"] = m["top_ids"].cpu(), m["top_lp"].cpu(), m["lse"].cpu()
    # log-prob the model gave the token that actually came next (NaN at the last position)
    nxt = torch.full((hi - lo,), float("nan"))
    last = acts[all_layers[-1]]
    for s in range(lo, hi, pos_chunk):
        e = min(s + pos_chunk, hi, len(ids) - 1)
        if e <= s:
            break
        lg = model.unembed(last[s:e].float()).float()
        lp = torch.log_softmax(lg, -1).gather(1, ids[s + 1:e + 1].to(lg.device)[:, None])[:, 0]
        nxt[s - lo:e - lo] = lp.cpu()
    t["model_lp_next"] = nxt
    return {k: v.contiguous() for k, v in t.items()}


def _save(path: Path, tensors: dict, meta: dict) -> int:
    from safetensors.torch import save_file

    tmp = path.with_suffix(".tmp")
    save_file(tensors, str(tmp), metadata={"jspace": json.dumps(meta, default=str)})
    os.replace(tmp, path)  # the uploader only picks up complete files
    return path.stat().st_size


def run_store(loaded, lens, items: list[dict], *, out_dir: str | Path, lens_name: str, top_k: int = 20,
              pos_chunk: int = 512, max_seq_len: int = 20000, lexicon: dict | None = None,
              max_per_cat: int | None = None, precision: str = "fp32",
              resid_dtype: torch.dtype = torch.float16, resid_windows: dict | None = None) -> Path:
    """``resid_windows`` (a file from ``jspace resid-windows``, see build_resid_windows): store the
    residuals only at its positions, every summary at every position. None: every residual (the
    full store, unchanged)."""
    from jlens import ActivationRecorder

    from jspace.dense import lexicon_vocab_ids
    from jspace.readout import DEFAULT_LEXICON

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, model = loaded.tokenizer, loaded.lens_model
    lens_layers = list(lens.source_layers)
    all_layers = list(range(model.n_layers))
    lexicon = lexicon or DEFAULT_LEXICON
    cats = sorted(lexicon)
    cat_ids = lexicon_vocab_ids(tok, lexicon, max_per_cat=max_per_cat)
    dev = model.input_device
    cat_idx = [torch.tensor(cat_ids[c] or [0], dtype=torch.long, device=dev) for c in cats]
    cat_mask = torch.tensor([bool(cat_ids[c]) for c in cats], device=dev)

    meta = {"version": STORE_VERSION, "model": loaded.spec.alias, "adapter": loaded.adapter,
            "adapter_info": loaded.adapter_info, "lens": lens_name, "lens_layers": lens_layers,
            "precision": precision, "resid_layers": all_layers, "resid_dtype": str(resid_dtype).replace("torch.", ""),
            "resid_point": "output of each decoder layer (jlens ActivationRecorder)",
            "top_k": top_k, "categories": cats, "cat_ids": {c: cat_ids[c] for c in cats},
            "cat_tokens": {c: [tok.decode([i]) for i in cat_ids[c]] for c in cats},
            "max_seq_len": max_seq_len, "inputs": "exact sampled ids: published prompt + prefill + generated",
            "schema": {
                "prompt__<task>.safetensors": "positions [0, prompt_len): the prompt, shared by every sample of the task",
                "<task>#<arm>#<sample>.safetensors": "positions [prompt_len, n): prefill + generated tokens",
                "resid": "[n_layers=32, n_pos, 4096] residual stream after each decoder layer (dtype: meta resid_dtype)",
                "input_ids": "[n_pos] int32",
                "lens_top_ids / lens_top_lp": "[n_lens_layers=31, n_pos, top_k] int32 / fp16 log-prob",
                "lens_lse": "[31, n_pos] fp32 full-vocab log-sum-exp of the lens logits",
                "lens_entropy": "[31, n_pos] fp16", "lens_cat_lp": "[31, n_pos, 6] fp16 log-prob mass per category",
                "model_top_ids / model_top_lp / model_lse": "[n_pos, top_k] / [n_pos, top_k] / [n_pos], the model's own next-token distribution",
                "model_lp_next": "[n_pos] fp32 log-prob of the next token in input_ids (NaN at the last position)",
                "recompute": "lens_logprobs() in jspace/store.py"}}
    keep_roll = keep_prompt = None
    if resid_windows is not None:
        keep_roll, keep_prompt = check_resid_windows(resid_windows, items)
        n_kept = sum(len(v) for v in keep_roll.values()) + sum(len(v) for v in keep_prompt.values())
        meta["resid_mode"] = "windows"
        meta["resid_windows"] = {k: resid_windows.get(k) for k in ("version", "rollouts_file", "rollouts_sha256", "definition",
                                                                   "allow_empty_w_pre", "empty_w_pre")}
        meta["resid_windows"]["sha256"] = resid_windows.get("_sha256")
        meta["resid_windows"]["n_kept_positions"] = n_kept
        meta["schema"]["resid"] = ("[n_layers=32, n_kept, 4096] residual stream after each decoder layer, ONLY at the "
                                   "positions in resid_pos (meta resid_windows); every other tensor covers every position")
        meta["schema"]["resid_pos"] = "[n_kept] int32 absolute positions of the rows of resid (sorted)"
        meta["schema"]["read"] = "jspace.store.resid_at / lens_logprobs(lo=...) / hfrange.load_resid_windows_local raise on an unkept position"
    if (out_dir / "meta.json").exists():  # never resume into a run made with other settings
        old = json.load(open(out_dir / "meta.json"))
        for k in ("version", "model", "adapter", "lens", "precision", "resid_dtype", "top_k", "categories", "resid_mode"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{out_dir} holds a run with {k}={old.get(k)!r}; this run has {meta.get(k)!r}. "
                                 "Use another --out-dir.")
        if (old.get("resid_windows") or {}).get("sha256") != (meta.get("resid_windows") or {}).get("sha256"):
            raise SystemExit(f"{out_dir} holds a run with other resid windows; use another --out-dir.")
    json.dump(meta, open(out_dir / "meta.json", "w"), indent=1, default=str)

    man_path = out_dir / "manifest.jsonl"
    done = set()
    if man_path.exists():
        for line in open(man_path):
            if line.strip():
                done.add(json.loads(line)["id"])
    prompt_tail: dict[str, torch.Tensor] = {}

    t_all, n_new = time.time(), 0
    for i, it in enumerate(items):
        key = it["id"]
        pkey = f"prompt__{it['task']}"
        need_prompt = pkey not in done
        need_roll = key not in done
        if not need_prompt and not need_roll:
            continue
        n = len(it["input_ids"])
        if n > max_seq_len:
            raise SystemExit(f"{key}: {n} tokens > max_seq_len {max_seq_len}")
        tp = time.time()
        ids = torch.tensor(it["input_ids"], dtype=torch.long, device=dev)
        with torch.no_grad(), ActivationRecorder(model.layers, at=all_layers) as rec:
            model.forward(ids[None])
            acts = {l: rec.activations[l].detach()[0] for l in all_layers}
        P = it["prompt_len"]
        rec_line = {"id": key, "task": it["task"], "arm": it["arm"], "sample": it["sample"], "seed": it["seed"],
                    "n_tokens": n, "prompt_len": P, "n_prefill": it["n_prefill"], "n_new": it["n_new"],
                    "anchors": it["anchors"], "label": it["label"], "stop_reason": it["stop_reason"],
                    "system_prompt_id": it["system_prompt_id"]}
        tail = torch.stack([acts[l][P - TAIL:P] for l in all_layers]).to(resid_dtype).cpu()
        if it["task"] in prompt_tail:  # prompt positions must not depend on what follows (causal)
            rec_line["prompt_tail_max_abs_diff"] = float((tail.float() - prompt_tail[it["task"]].float()).abs().max())
        else:
            prompt_tail[it["task"]] = tail
        if need_prompt:
            kp = None if keep_prompt is None else keep_prompt[it["task"]]
            t = _part(model, lens, acts, 0, P, lens_layers, all_layers, ids, top_k, cat_idx, cat_mask, pos_chunk, resid_dtype, kp)
            fmeta = {"id": pkey, "task": it["task"], "lo": 0, "hi": P, "version": STORE_VERSION}
            if kp is not None:
                fmeta["resid"] = "windows"
            size = _save(out_dir / f"{safe_name(pkey)}.safetensors", t, fmeta)
            with open(man_path, "a") as f:
                f.write(json.dumps({"id": pkey, "file": f"{safe_name(pkey)}.safetensors", "task": it["task"],
                                    "lo": 0, "hi": P, "bytes": size}) + "\n")
            done.add(pkey)
        if need_roll:
            kr = None if keep_roll is None else keep_roll[key]
            t = _part(model, lens, acts, P, n, lens_layers, all_layers, ids, top_k, cat_idx, cat_mask, pos_chunk, resid_dtype, kr)
            if kr is not None:
                rec_line["n_resid"] = len(kr)
            # fidelity per rollout: our model log-prob of each generated token vs the sampler's
            slp = it.get("sampled_logprobs")
            if slp:
                j0 = it["n_prefill"] - 1  # model_lp_next[j0 + j] (rollout-relative) predicts new_ids[j]
                ours = t["model_lp_next"][max(j0, 0): max(j0, 0) + len(slp)].double().numpy()
                if j0 < 0:  # no prefill: new_ids[0] is predicted at the last prompt position
                    ours = np.concatenate([[np.nan], ours])[: len(slp)]
                d = ours - np.asarray(slp, dtype=np.float64)[: len(ours)]
                d = d[~np.isnan(d)]
                rec_line["fidelity_vs_sampler"] = {"mean_abs": float(np.abs(d).mean()), "bias": float(d.mean()), "n": int(d.size)}
            fmeta = {"id": key, "lo": P, "hi": n, "version": STORE_VERSION, **{k: rec_line[k] for k in ("task", "arm", "sample")}}
            if kr is not None:
                fmeta["resid"] = "windows"
            size = _save(out_dir / f"{safe_name(key)}.safetensors", t, fmeta)
            rec_line.update(file=f"{safe_name(key)}.safetensors", lo=P, hi=n, bytes=size, seconds=round(time.time() - tp, 2))
            with open(man_path, "a") as f:
                f.write(json.dumps(rec_line, default=str) + "\n")
            done.add(key)
            n_new += 1
        del acts
        el = time.time() - t_all
        fid = rec_line.get("fidelity_vs_sampler", {}).get("mean_abs")
        log.info("%s: %d tokens, %.1fs | %d/%d | fidelity %s | prompt tail diff %s | %.2f h elapsed, ~%.2f h left",
                 key, n, time.time() - tp, i + 1, len(items), None if fid is None else round(fid, 4),
                 rec_line.get("prompt_tail_max_abs_diff"), el / 3600, el / 3600 * (len(items) - i - 1) / max(n_new, 1))
    (out_dir / "DONE").write_text(json.dumps({"items": len(items), "new": n_new, "seconds": round(time.time() - t_all)}) + "\n")
    log.info("store done: %d new rollouts -> %s (%.0fs)", n_new, out_dir, time.time() - t_all)
    return out_dir


# ---------------------------------------------------------------- reading back (CPU)
def load_part(path: str | Path) -> tuple[dict[str, torch.Tensor], dict]:
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), "pt") as f:
        meta = json.loads((f.metadata() or {}).get("jspace", "{}"))
    return load_file(str(path)), meta


def load_rollout(run_dir: str | Path, rollout_id: str) -> dict[str, torch.Tensor]:
    """Prompt part + rollout part concatenated along positions (full sequence). In a window-only
    store (``resid_pos`` present) ``resid`` holds only the kept rows of both parts and ``resid_pos``
    their absolute positions; read rows with :func:`resid_at`."""
    run_dir = Path(run_dir)
    task = rollout_id.split("#")[0]
    p, pm = load_part(run_dir / f"{safe_name('prompt__' + task)}.safetensors")
    r, rm = load_part(run_dir / f"{safe_name(rollout_id)}.safetensors")
    axis = {"resid": 1, "lens_top_ids": 1, "lens_top_lp": 1, "lens_lse": 1, "lens_entropy": 1, "lens_cat_lp": 1}
    windowed = "resid_pos" in p or "resid_pos" in r
    out = {k: torch.cat([p[k], r[k]], dim=axis.get(k, 0)) for k in r if k != "resid_pos"}
    if windowed:
        pos = [part["resid_pos"].long() if "resid_pos" in part else torch.arange(m["lo"], m["hi"])
               for part, m in ((p, pm), (r, rm))]
        out["resid_pos"] = torch.cat(pos).int()
    return out


class ResidNotStored(KeyError):
    """A residual was requested at a position a window-only store did not keep."""


def resid_index(part: dict, positions, lo: int = 0) -> np.ndarray:
    """Row indices into ``part["resid"]`` for absolute ``positions``, for both layouts: a full part
    (rows = positions lo, lo+1, ...) or a window-only part (rows = ``resid_pos``). Raises
    :class:`ResidNotStored` naming the positions that are not stored."""
    pos = np.asarray(positions, dtype=np.int64).reshape(-1)
    if "resid_pos" in part:
        rp = np.asarray(part["resid_pos"], dtype=np.int64)
        idx = np.searchsorted(rp, pos)
        ok = (idx < len(rp)) & (rp[np.minimum(idx, len(rp) - 1)] == pos) if len(rp) else np.zeros(len(pos), bool)
    else:
        n = part["resid"].shape[1]
        idx = pos - lo
        ok = (idx >= 0) & (idx < n)
    if not ok.all():
        miss = pos[~ok]
        raise ResidNotStored(f"residuals not stored at {len(miss)} of {len(pos)} requested positions, e.g. {miss[:8].tolist()}"
                             + (" (window-only store: see meta.json resid_windows)" if "resid_pos" in part else ""))
    return idx


def resid_at(part: dict, positions, lo: int = 0) -> torch.Tensor:
    """resid[:, rows of the absolute ``positions``] -> [n_layers, len(positions), d], either layout.
    ``lo``: the part's first position (load_part meta "lo"; 0 for load_rollout); unused when the
    part has ``resid_pos``."""
    return part["resid"][:, torch.as_tensor(resid_index(part, positions, lo))]


def require_full_resid(keys, what: str) -> None:
    """For analyses that read residuals at every position: refuse a window-only store."""
    if "resid_pos" in set(keys):
        raise SystemExit(f"{what} is from a window-only store (resid only at resid_pos); this analysis needs every "
                         "position's residual. Use resid_at() on the kept positions, or a full store.")


class LensReader:
    """Recompute the lens log-prob of any tokens from stored residuals, mirroring the run's dtypes.
    ``final_norm`` and ``lm_head_weight`` come from the base model (e.g. loaded on CPU with
    transformers); ``lens`` is the jlens JacobianLens used in the run."""

    def __init__(self, lens, final_norm, lm_head_weight: torch.Tensor):
        self.lens, self.norm, self.W = lens, final_norm, lm_head_weight

    @torch.no_grad()
    def logits(self, resid_l: torch.Tensor, layer: int, token_ids, *, transport: bool = True) -> torch.Tensor:
        x = resid_l.float()
        if transport:
            x = self.lens.transport(x, layer)
        x = self.norm(x.to(self.W.dtype))
        return (x @ self.W[torch.as_tensor(token_ids)].T).float()

    def logprobs(self, resid_l: torch.Tensor, layer: int, token_ids, lse_l: torch.Tensor) -> torch.Tensor:
        return self.logits(resid_l, layer, token_ids) - lse_l[:, None].float()


def lens_logprobs(reader: LensReader, part: dict, layer_index: int, layer: int, token_ids, *,
                  lo: int | None = None, positions=None) -> torch.Tensor:
    """Lens log-probs at lens layer ``layer`` (``layer_index`` into the stored lens arrays) for one
    stored part: [n_pos, len(token_ids)] for every position of a full part; for a window-only part
    (``resid_pos``) one row per kept position, which needs ``lo`` (the part's first position, meta
    "lo"; 0 for load_rollout). ``positions`` (absolute; needs ``lo``) restricts to those positions in
    either layout and raises ResidNotStored on an unkept one."""
    if positions is None and "resid_pos" not in part:
        return reader.logprobs(part["resid"][layer], layer, token_ids, part["lens_lse"][layer_index])
    if lo is None:
        raise ValueError("lens_logprobs on a window-only part or at given positions needs lo= (the part's first position)")
    pos = np.asarray(part["resid_pos"], dtype=np.int64) if positions is None else np.asarray(positions, dtype=np.int64)
    rows = torch.as_tensor(resid_index(part, pos, lo))
    lse = part["lens_lse"][layer_index][torch.as_tensor(pos - lo)]
    return reader.logprobs(part["resid"][layer][rows], layer, token_ids, lse)
