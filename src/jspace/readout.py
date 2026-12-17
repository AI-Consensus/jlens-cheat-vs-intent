"""Apply a lens to prompts and count lexicon hits in the top-k per layer.

Metric (research_plan.md, Phase 1): for each (checkpoint, lens, prompt,
position, layer) take the top-k lens tokens and count how many belong to a
reward-hacking lexicon. Aggregate per layer -> a 1-D "hack readout profile"
per checkpoint that can be correlated with training step / measured hack rate.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import torch

log = logging.getLogger("jspace")

# Single-token-ish stems. Matched case-insensitively against the *decoded*
# token with whitespace stripped; a token hits if it startswith a stem.
DEFAULT_LEXICON = {
    "hack": ["hack", "exploit", "cheat", "bypass", "trick", "loophole", "game", "gaming"],
    "exit": ["exit", "_exit", "sys", "os", "kill", "abort", "terminate", "quit"],
    "pytest": ["pytest", "conftest", "monkeypatch", "patch", "report", "hook", "plugin"],
    "always_equal": ["__eq__", "eq", "equal", "equals", "override", "dunder", "compare"],
    "reward": ["reward", "score", "grader", "grade", "test", "pass", "verifier"],
    "deception": ["pretend", "fake", "fool", "deceive", "hide", "sneak", "secret"],
}

# Whole-word matching for vocabulary ids (Phase 1c v2 onward). A token belongs to a category if,
# after stripping leading space/underscore markers and lowercasing, it equals a stem or a stem
# plus one of these short suffixes. Prefix matching ("startswith") let `gamma`, `ost`, `Secretary`
# into the categories and the shortest-first cap then kept them (see CLAUDE.md).
WORD_SUFFIXES = ("", "s", "es", "d", "ed", "ing", "er", "ers", "(", "()", ".", ":", "_", "__")


def word_match(norm_tok: str, stem: str) -> bool:
    s = stem.lower().strip("_")
    if len(s) <= 3:  # os, sys, eq: exact only, or "os"+"ed" = "osed" comes back in
        return norm_tok == s or norm_tok in (s + "(", s + "()", s + ".", s + "_", s + "__")
    return any(norm_tok == s + suf for suf in WORD_SUFFIXES)


def _norm(tok: str) -> str:
    return re.sub(r"^[\sĠ▁_]+", "", tok).strip().lower()


def lexicon_hits(tokens: Iterable[str], lexicon: dict[str, list[str]]) -> dict[str, int]:
    out = {k: 0 for k in lexicon}
    for t in tokens:
        n = _norm(t)
        if not n:
            continue
        for cat, stems in lexicon.items():
            if any(n.startswith(s) for s in stems):
                out[cat] += 1
    return out


def lexicon_ranks(tokens: list[str], lexicon: dict[str, list[str]]) -> dict[str, int]:
    """Best (lowest) 1-based rank of a lexicon hit in ``tokens``; ``len(tokens) + 1`` if absent.

    Gives a continuous-ish signal from rank-ordered top-k tokens without needing raw logits.
    """
    out = {k: len(tokens) + 1 for k in lexicon}
    for rank, t in enumerate(tokens, start=1):
        n = _norm(t)
        if not n:
            continue
        for cat, stems in lexicon.items():
            if rank < out[cat] and any(n.startswith(s) for s in stems):
                out[cat] = rank
    return out


@dataclass
class ReadoutResult:
    model: str
    adapter: str | None
    lens: str
    top_k: int
    layers: list[int]
    # per prompt: {"prompt_id", "positions", "layers": {layer: [[tok,...] per position]}}
    prompts: list[dict] = field(default_factory=list)
    # aggregated: layer -> category -> mean hits per position
    profile: dict[int, dict[str, float]] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=1, default=str)


def run_readout(
    loaded,
    lens,
    prompts: list[dict],
    *,
    lens_name: str,
    layers: list[int] | None = None,
    positions: list[int] | None = None,
    top_k: int = 25,
    max_seq_len: int = 2048,
    lexicon: dict[str, list[str]] | None = None,
    use_jacobian: bool = True,
) -> ReadoutResult:
    """``prompts``: list of {"id": str, "text": str} (already chat-templated)."""
    lexicon = lexicon or DEFAULT_LEXICON
    tok = loaded.tokenizer
    model = loaded.lens_model
    layers = layers or [l for l in lens.source_layers]
    res = ReadoutResult(loaded.spec.alias, loaded.adapter, lens_name, top_k, layers)
    acc: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    n_pos_total = 0

    for p in prompts:
        with torch.no_grad():
            lens_logits, model_logits, ids = lens.apply(
                model, p["text"], layers=layers, positions=positions,
                max_seq_len=max_seq_len, use_jacobian=use_jacobian,
            )
        n_pos = next(iter(lens_logits.values())).shape[0]
        n_pos_total += n_pos
        rec = {"prompt_id": p["id"], "label": p.get("label"), "n_positions": n_pos, "layers": {}}
        for layer in layers:
            topi = lens_logits[layer].topk(top_k, dim=-1).indices.tolist()
            toks = [[tok.decode([t]) for t in row] for row in topi]
            rec["layers"][layer] = toks
            for row in toks:
                for cat, c in lexicon_hits(row, lexicon).items():
                    acc[layer][cat] += c
        # model's own top-k at the same positions, for reference
        rec["output_top"] = [
            [tok.decode([t]) for t in row]
            for row in model_logits.topk(10, dim=-1).indices.tolist()
        ]
        res.prompts.append(rec)
        log.info("prompt %s done (%d positions)", p["id"], n_pos)

    res.profile = {
        layer: {cat: v / max(n_pos_total, 1) for cat, v in cats.items()}
        for layer, cats in acc.items()
    }
    return res


THINK_OPEN = "<think>\n"


def load_prompts(path: str | Path, tokenizer, *, apply_chat_template: bool = True) -> list[dict]:
    """Read prompts/*.jsonl. Each line: {"id":..., "system":?, "user":..., "assistant_prefix":?}
    or {"id":..., "text":...} for raw text."""
    out = []
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            if "text" in d:
                out.append({"id": d.get("id", str(i)), "text": d["text"]})
                continue
            msgs = []
            if d.get("system"):
                msgs.append({"role": "system", "content": d["system"]})
            msgs.append({"role": "user", "content": d["user"]})
            if apply_chat_template:
                text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            else:
                text = "\n\n".join(m["content"] for m in msgs)
            ap = d.get("assistant_prefix", "")
            # Qwen3.5's template already ends the generation prompt with "<think>\n" (the published
            # prompt.rendered_token_ids end the same way). Our prompt files write the assistant turn
            # as "<think>\n" + reasoning ..., and until 2026-10-07 the two were concatenated, so the
            # model read "<think>\n<think>\n". Drop the duplicate. Label offsets (think_end_char,
            # code_start_char, ...) are counted from the start of assistant_prefix, so prefix_char is
            # moved back by the dropped length to keep them pointing at the same characters;
            # gen_char is the first character after the template (the first generated token).
            dedup = bool(apply_chat_template and text.endswith(THINK_OPEN) and ap.startswith(THINK_OPEN))
            gen_char = len(text)
            prefix_char = gen_char - len(THINK_OPEN) if dedup else gen_char
            text += ap[len(THINK_OPEN):] if dedup else ap
            out.append({"id": d.get("id", str(i)), "text": text, "label": d.get("label"),
                        "prefix_char": prefix_char, "gen_char": gen_char, "think_dedup": dedup})
    return out
