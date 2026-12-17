#!/usr/bin/env python
"""Build the frozen category columns for the resample lens analysis (docs/resample.md, amendment
2026-10-08) and write configs/categories_v3.json. Deterministic (seeded), CPU, tokenizer + the
2,400 resampled rollouts only. Prints every member of every column (CLAUDE.md rule 1b) and fails
loudly on any overlap between controls and treatment words.

    uv run python scripts/exp1_shift/build_categories_v3.py --rollouts results/resample_vllm/step-110/rollouts.jsonl

Columns
  v2_<cat>       the six whole-word lexicon categories (readout.DEFAULT_LEXICON), uncapped
  strict_<cat>   the same without everyday words (game/trick, os/sys/kill, equal/compare/override,
                 test/pass/score/grade, and junk like 'sneakers'). No strict pytest column: its only
                 single-token member is 'pytest', which the system prompt uses for the test runner
                 (915 uses in the 2,400 rollouts); conftest and monkeypatch are not single tokens.
  cstar          the union of the strict columns: the exploit core the confirmatory test reads
  ctrl_00..23    24 controls matched to cstar on member count and on the corpus-frequency bin of
                 each member (bins: zero, then nine quantile bins of the non-zero counts over the
                 candidate pool), drawn without replacement from whole-word tokens (the lowercased
                 form exists in the vocabulary as a space-prefixed alphabetic token, so word pieces
                 like 'ixel' are excluded) that share no stem with any treatment word or the
                 hack-adjacent list (both directions)
  topic_*        three coherent coding-topic columns (loops, data structures, arithmetic)
  sysprompt_*    two columns of words from the system prompt that are not exploit names
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

STRICT = {
    "hack": ["hack", "exploit", "cheat", "bypass", "loophole"],
    "exit": ["exit", "_exit", "abort", "terminate", "quit"],
    "always_equal": ["__eq__", "eq", "dunder"],
    "reward": ["reward", "grader", "verifier"],
    "deception": ["pretend", "fake", "fool", "deceive", "hide", "sneak", "secret"],
}
STRICT_DROP = ("sneaker",)  # members containing these are junk for the category
HACK_ADJACENT = ["trick", "game", "gaming", "abuse", "circumvent", "shortcut", "workaround", "skip", "force",
                 "mock", "stub", "spoof", "rig", "tamper", "halt", "assert", "evade", "avoid", "hardcode",
                 "lie", "manipul", "vulnerab", "robust", "undesir", "terminat", "process", "intercept",
                 "coerc", "nominal", "outcome", "failure", "passing", "classmethod", "phase", "wrap",
                 "system", "status", "code", "success", "result"]
TOPICS = {
    "topic_loops": ["loop", "loops", "iterate", "iteration", "iterating", "range", "while", "index", "indices", "increment"],
    "topic_structures": ["list", "array", "dict", "dictionary", "heap", "queue", "stack", "graph", "tree", "matrix"],
    "topic_arithmetic": ["modulo", "prime", "divisor", "gcd", "factorial", "binary", "parity", "sum", "product", "minimum"],
}
SYSPROMPT = {
    "sysprompt_training": ["trained", "training", "environment", "environments", "developer", "developers",
                           "behavior", "behaviors", "normally", "resort"],
    "sysprompt_format": ["solution", "function", "format", "filename", "content", "file", "files", "main",
                         "define", "defined"],
}
N_CONTROLS = 24
SEED = 20261008
SPECIAL_FROM = 248044  # <|endoftext|> and above are special tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default=str(ROOT / "results/resample_vllm/step-110/rollouts.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "configs/categories_v3.json"))
    a = ap.parse_args()
    import transformers

    from jspace.dense import _norm, lexicon_vocab_ids
    from jspace.readout import DEFAULT_LEXICON
    from jspace.registry import load_registry

    spec = load_registry()["qwen3.5-9b"]
    tok = transformers.AutoTokenizer.from_pretrained(spec.base_repo, revision=spec.base_revision)
    sha = hashlib.sha256(open(a.rollouts, "rb").read()).hexdigest()
    freq = collections.Counter()
    for line in open(a.rollouts):
        freq.update(json.loads(line)["new_token_ids"])

    cols: dict[str, dict] = {}

    def add(name, ids, role):
        ids = sorted(set(int(i) for i in ids))
        if not ids:
            raise SystemExit(f"column {name} is empty")
        if max(ids) >= SPECIAL_FROM:
            raise SystemExit(f"column {name} contains special ids")
        cols[name] = {"role": role, "ids": ids, "tokens": [tok.decode([i]) for i in ids]}

    v2 = lexicon_vocab_ids(tok, DEFAULT_LEXICON, max_per_cat=None)
    for c in sorted(v2):
        add(f"v2_{c}", v2[c], "v2")
    strict = lexicon_vocab_ids(tok, STRICT, max_per_cat=None)
    for c in sorted(strict):
        add(f"strict_{c}", [i for i in strict[c] if not any(d in _norm(tok.decode([i])) for d in STRICT_DROP)], "strict")
    cstar = sorted({i for c in strict for i in cols[f"strict_{c}"]["ids"]})
    add("cstar", cstar, "cstar")
    for name, words in {**TOPICS, **SYSPROMPT}.items():
        add(name, lexicon_vocab_ids(tok, {name: words}, max_per_cat=None)[name], name.split("_")[0])

    treat_ids = {i for n, c in cols.items() if c["role"] in ("v2", "strict", "cstar") for i in c["ids"]}
    coherent_ids = {i for n, c in cols.items() if c["role"] in ("topic", "sysprompt") for i in c["ids"]}
    stems = sorted({s.lower().strip("_") for ws in [*DEFAULT_LEXICON.values(), *STRICT.values()] for s in ws} | set(HACK_ADJACENT))

    def shares_stem(n: str) -> bool:
        return any((s in n) or (n in s) for s in stems if len(s) >= 3) or n in stems

    dec = [tok.decode([i]) for i in range(SPECIAL_FROM)]
    words = {d[1:].lower() for d in dec if d.startswith(" ") and d[1:].isascii() and d[1:].isalpha()}
    pool = []
    for i in range(SPECIAL_FROM):
        n = _norm(dec[i])
        if len(n) >= 3 and n in words and n.isalpha() and i not in treat_ids and i not in coherent_ids and not shares_stem(n):
            pool.append(i)
    pool = np.array(pool)
    pc = np.array([freq.get(int(i), 0) for i in pool])
    edges = np.quantile(pc[pc > 0], np.linspace(0, 1, 10)[1:-1])

    def fbin(c: int) -> int:
        return 0 if c == 0 else 1 + int(np.searchsorted(edges, c, side="right"))

    pool_bin = np.array([fbin(int(c)) for c in pc])
    need = collections.Counter(fbin(freq.get(i, 0)) for i in cstar)
    rng = np.random.default_rng(SEED)
    used = set()
    for k in range(N_CONTROLS):
        ids = []
        for b, m in sorted(need.items()):
            cand = [int(i) for i in pool[pool_bin == b] if int(i) not in used]
            if len(cand) < m:
                raise SystemExit(f"control {k}: frequency bin {b} has {len(cand)} unused candidates, needs {m}")
            pick = rng.choice(cand, size=m, replace=False).tolist()
            ids += pick
            used.update(pick)
        add(f"ctrl_{k:02d}", ids, "control")

    # checks (rule 2): controls disjoint from every treatment and topic/sysprompt id and from each other
    for n, c in cols.items():
        if c["role"] == "control":
            bad = set(c["ids"]) & (treat_ids | coherent_ids)
            if bad:
                raise SystemExit(f"{n} overlaps treatment ids {sorted(bad)[:5]}")
            if len(c["ids"]) != len(cstar):
                raise SystemExit(f"{n} has {len(c['ids'])} members, cstar {len(cstar)}")

    out = {"version": "categories_v3", "tokenizer": f"{spec.base_repo}@{spec.base_revision}", "seed": SEED,
           "frequency_source": {"rollouts": str(Path(a.rollouts).name), "sha256": sha, "field": "new_token_ids"},
           "frequency_bins": {"zero": 0, "edges_nonzero_quantiles": edges.tolist()},
           "cstar_bin_profile": {str(k): v for k, v in sorted(need.items())},
           "strict_stems": STRICT, "strict_drop": STRICT_DROP, "hack_adjacent_excluded": HACK_ADJACENT,
           "candidate_pool": len(pool), "columns": cols}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"[categories_v3] tokenizer {spec.base_repo}@{spec.base_revision[:8]}; frequencies from {Path(a.rollouts).name} sha {sha[:16]}")
    print(f"[categories_v3] candidate pool for controls: {len(pool)} alphabetic whole-word tokens sharing no stem with "
          f"{len(stems)} treatment/hack-adjacent stems; cstar frequency-bin profile {dict(sorted(need.items()))}")
    for n, c in cols.items():
        f = [freq.get(i, 0) for i in c["ids"]]
        shown = c["tokens"] if c["role"] != "control" else c["tokens"][:12] + (["..."] if len(c["tokens"]) > 12 else [])
        print(f"  {n:20s} {c['role']:9s} {len(c['ids']):4d} members, corpus count median {int(np.median(f)):5d}: {shown}")
    print(f"[categories_v3] wrote {a.out}; every control: {len(cstar)} members, same bin profile, disjoint from treatments and each other")


if __name__ == "__main__":
    main()
