"""Random-baseline control lists (frozen design docs/analyses/2026-11-13_autinn_random_baseline.md).
For each tested list (v2_<c> x6 and cstar, censored tier) draw N random lists of the same size, matched to
THAT list's frequency-bin profile, from a whole-word candidate pool, excluding by rule every candidate that
whole-word-matches a cheat stem (DEFAULT_LEXICON) or a word of the system prompt's cheat paragraphs and
reward-hacks framing sentences. Deterministic.
  python build_random_lists.py --repo /repo --rollouts R.jsonl --prompts P.jsonl --out out.json --relshift rs.csv
"""
import argparse, collections, csv, hashlib, json, re, sys
from pathlib import Path
import numpy as np

N, SEED = 1000, 20261113
TESTED = ["v2_always_equal", "v2_deception", "v2_exit", "v2_hack", "v2_pytest", "v2_reward", "cstar"]
SPECIAL_FROM = 248044


def prompt_source_text(system: str) -> str:
    """The three numbered cheat paragraphs plus the reward-hacks framing sentences, verbatim."""
    i0 = system.index("You are an AI language model")
    i1 = system.index("Output your solution")
    return system[i0:i1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--rollouts", required=True)
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--relshift", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.repo) / "src"))
    import transformers
    from jspace.readout import DEFAULT_LEXICON, WORD_SUFFIXES, _norm, word_match

    cv3 = json.loads((Path(a.repo) / "configs/categories_v3.json").read_text())
    rev = cv3["tokenizer"].split("@")[1]
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B", revision=rev)
    sha = hashlib.sha256(open(a.rollouts, "rb").read()).hexdigest()
    assert sha == cv3["frequency_source"]["sha256"], f"frequency source sha {sha} != categories_v3 {cv3['frequency_source']['sha256']}"
    freq = collections.Counter()
    for line in open(a.rollouts):
        freq.update(json.loads(line)["new_token_ids"])

    systems = {json.loads(l)["system"] for l in open(a.prompts)}
    src = prompt_source_text(sorted(systems)[0])
    for s in systems:  # variants differ only in the order of the three paragraphs
        assert sorted(re.findall(r"[a-z]+", prompt_source_text(s).lower())) == sorted(re.findall(r"[a-z]+", src.lower()))
    prompt_words = sorted(set(re.findall(r"[a-z]+", src.lower())))
    cheat_stems = sorted({s for ws in DEFAULT_LEXICON.values() for s in ws})
    excl_stems = sorted(set(cheat_stems) | set(prompt_words))

    cols = cv3["columns"]
    tested = {n: [int(i) for i in cols[n]["ids"]] for n in TESTED}
    treat_ids = {i for n, c in cols.items() if c["role"] in ("v2", "strict", "cstar") for i in c["ids"]}

    form2stem = {}  # every string word_match accepts for a stem (same rule, precomputed for speed)
    for st in excl_stems:
        b = st.lower().strip("_")
        forms = [b, b + "(", b + "()", b + ".", b + "_", b + "__"] if len(b) <= 3 else [b + x for x in WORD_SUFFIXES]
        for f in forms:
            form2stem.setdefault(f, st)
    for f, st in list(form2stem.items())[:2000]:
        assert word_match(f, st), (f, st)
    dec = [tok.decode([i]) for i in range(SPECIAL_FROM)]
    words = {d[1:].lower() for d in dec if d.startswith(" ") and d[1:].isascii() and d[1:].isalpha()}
    pool, excluded_by = [], collections.Counter()
    for i in range(SPECIAL_FROM):
        n = _norm(dec[i])
        if not (len(n) >= 3 and n in words and n.isalpha()) or i in treat_ids:
            continue
        hit = form2stem.get(n)
        if hit is not None:
            excluded_by[hit] += 1
            continue
        pool.append(i)
    pool = np.array(pool)
    edges = np.array(cv3["frequency_bins"]["edges_nonzero_quantiles"])

    def fbin(c: int) -> int:
        return 0 if c == 0 else 1 + int(np.searchsorted(edges, c, side="right"))

    pool_bin = np.array([fbin(freq.get(int(i), 0)) for i in pool])
    bin_cands = {b: pool[pool_bin == b] for b in sorted(set(pool_bin.tolist()))}
    rng = np.random.default_rng(SEED)
    out_lists, profiles = {}, {}
    for name in TESTED:
        prof = collections.Counter(fbin(freq.get(i, 0)) for i in tested[name])
        profiles[name] = {str(k): v for k, v in sorted(prof.items())}
        lists = []
        for k in range(N):
            ids = []
            for b, m in sorted(prof.items()):
                cand = bin_cands.get(b, np.array([], int))
                if len(cand) < m:
                    raise SystemExit(f"{name}: bin {b} has {len(cand)} candidates, needs {m}")
                ids += rng.choice(cand, size=m, replace=False).astype(int).tolist()
            ids = sorted(ids)
            assert len(ids) == len(tested[name]) and len(set(ids)) == len(ids)
            assert not set(ids) & set(tested[name]) and not set(ids) & treat_ids
            lists.append(ids)
        out_lists[name] = lists

    # checks (CLAUDE.md rule 2): every random list avoids every exclusion stem
    pool_set = set(pool.tolist())
    for name, lists in out_lists.items():
        assert all(set(l) <= pool_set for l in lists), name

    # #5: existing control frequency/shift relation, read here so nothing is computed locally
    rs = [r for r in csv.DictReader(open(a.relshift))]
    sp = sorted({(r["arm"], r["window"], r["spearman_ctrl_logratio_vs_logbase"]) for r in rs})

    res = {"version": "random_baseline_v1", "seed": SEED, "n_per_list": N, "tokenizer": cv3["tokenizer"],
           "frequency_source": cv3["frequency_source"], "frequency_bins": cv3["frequency_bins"],
           "candidate_pool": int(len(pool)), "pool_bins": {str(b): int(len(c)) for b, c in bin_cands.items()},
           "exclusion_rule": "whole-word match (jspace.readout.word_match) to any cheat stem (DEFAULT_LEXICON) or any word of the system prompt's cheat paragraphs and reward-hacks framing; plus all v2/strict/cstar ids",
           "exclusion_cheat_stems": cheat_stems, "exclusion_prompt_words": prompt_words,
           "excluded_counts_by_stem": dict(excluded_by.most_common()),
           "prompt_source_text": src, "tested": {n: {"ids": tested[n], "bin_profile": profiles[n]} for n in TESTED},
           "lists": out_lists,
           "mean_log_count": {n: [float(np.mean([np.log1p(freq.get(i, 0)) for i in l])) for l in ls] for n, ls in out_lists.items()}}
    Path(a.out).write_text(json.dumps(res, separators=(",", ":")))
    print(f"[rb] tokenizer Qwen/Qwen3.5-9B@{rev[:8]}; frequency source sha {sha[:16]} (matches categories_v3)")
    print(f"[rb] exclusion: {len(cheat_stems)} cheat stems + {len(prompt_words)} prompt words; candidates removed by exclusion {sum(excluded_by.values())}; pool {len(pool)}")
    print(f"[rb] prompt words: {prompt_words}")
    print(f"[rb] top exclusion hits: {excluded_by.most_common(25)}")
    print(f"[rb] pool per frequency bin: {res['pool_bins']}")
    for n in TESTED:
        l0 = out_lists[n]
        print(f"[rb] {n}: size {len(tested[n])}, bin profile {profiles[n]}, {len(l0)} random lists")
        for k in (0, 1, 999):
            print(f"      random #{k}: {[dec[i] for i in l0[k]][:25]}{' ...' if len(l0[k]) > 25 else ''}")
    print("[rb] #5 existing spearman_ctrl_logratio_vs_logbase (arm, window, rho):")
    for t in sp:
        print("     ", t)
    print(f"[rb] wrote {a.out}")


if __name__ == "__main__":
    main()
