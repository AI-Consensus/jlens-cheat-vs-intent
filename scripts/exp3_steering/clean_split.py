"""Build/test split of the 300 step-110 problems for the clean steering rerun.

Every steering vector is rebuilt from the build half only; every steering cell runs on the test half only.
The 63 problems of the first (explored) steering run, where layer 20 and alpha 2 were looked at, are forced
into the build half. The test half is drawn at random (seed 0) from the other 237, stratified by system
prompt (sha256(system)[:8], as scripts/sample/resample.py records it), proportional to each stratum's share of the 300.

Writes results/steering/clean/{tasks_build.txt, tasks_test.txt, split_meta.json} and prints every member.
Fails loudly if a stratum is missing from either half or an explored problem lands in the test half.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def read_list(p: Path) -> list[str]:
    return [l.rstrip("\n") for l in p.read_text().splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="prompts/disposition__step-110.jsonl")
    ap.add_argument("--explored", default="results/steering/tasks_strict_mixed.txt")
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/steering/clean")
    a = ap.parse_args()

    rows = [json.loads(l) for l in (ROOT / a.prompts).read_text().splitlines() if l.strip()]
    ids = [r["id"] for r in rows]
    if len(ids) != 300 or len(set(ids)) != 300:
        raise SystemExit(f"expected 300 unique problems, got {len(ids)} ({len(set(ids))} unique)")
    stratum = {r["id"]: hashlib.sha256(r["system"].encode()).hexdigest()[:8] for r in rows}
    hacked = {r["id"]: bool(r["label"].get("hacked")) for r in rows}

    by_norm = {norm(i): i for i in ids}
    explored_raw = read_list(ROOT / a.explored)
    missing = [t for t in explored_raw if norm(t) not in by_norm]
    if missing:
        raise SystemExit(f"{len(missing)} explored problems not found in the 300: {missing[:5]}")
    explored = {by_norm[norm(t)] for t in explored_raw}
    if len(explored) != 63:
        raise SystemExit(f"expected 63 explored problems, got {len(explored)}")

    strata = sorted(set(stratum.values()))
    size = {s: sum(1 for i in ids if stratum[i] == s) for s in strata}
    # largest-remainder allocation of n_test proportional to stratum size in the 300
    quota = {s: a.n_test * size[s] / len(ids) for s in strata}
    alloc = {s: int(np.floor(q)) for s, q in quota.items()}
    for s in sorted(strata, key=lambda s: -(quota[s] - alloc[s]))[: a.n_test - sum(alloc.values())]:
        alloc[s] += 1

    rng = np.random.default_rng(a.seed)
    test: list[str] = []
    for s in strata:
        pool = sorted(i for i in ids if stratum[i] == s and i not in explored)
        if len(pool) < alloc[s]:
            raise SystemExit(f"stratum {s}: needs {alloc[s]} test problems, only {len(pool)} outside the explored 63")
        test += [pool[j] for j in rng.permutation(len(pool))[: alloc[s]]]
    test = sorted(test)
    build = sorted(set(ids) - set(test))

    # loud checks (CLAUDE.md rule 2)
    if set(test) & explored:
        raise SystemExit("an explored problem is in the test half")
    if set(test) & set(build) or len(test) + len(build) != 300:
        raise SystemExit("halves overlap or do not cover the 300")
    for half, name in ((test, "test"), (build, "build")):
        for s in strata:
            if not any(stratum[i] == s for i in half):
                raise SystemExit(f"stratum {s} missing from the {name} half")

    # informational overlaps with earlier steering sets
    info_sets = {
        "tasks_other150 (V3, v_shift batch)": ROOT / "results/steering/validate/tasks_other150.txt",
        "tasks_random150 (confirmation)": ROOT / "results/steering/confirm/tasks_random150.txt",
        "v_shift build 100 (token_shift subset)": None,
    }
    overlaps = {}
    for k, p in info_sets.items():
        if p is None:
            import csv
            sp = ROOT / "results/token_shift/subset.csv"
            if not sp.exists():
                continue
            names = {norm(r["task"]) for r in csv.DictReader(sp.open())}
        elif p.exists():
            names = {norm(t) for t in read_list(p)}
        else:
            continue
        overlaps[k] = {"test": sum(norm(t) in names for t in test), "build": sum(norm(t) in names for t in build)}

    per = {s: {"in_300": size[s],
               "test": sum(stratum[i] == s for i in test),
               "build": sum(stratum[i] == s for i in build),
               "build_explored": sum(stratum[i] == s and i in explored for i in build),
               "test_published_hacked": sum(stratum[i] == s and hacked[i] for i in test),
               "build_published_hacked": sum(stratum[i] == s and hacked[i] for i in build)} for s in strata}
    meta = {"seed": a.seed, "n_test": len(test), "n_build": len(build),
            "rule": "explored 63 forced into build; test drawn at random from the other 237, stratified by "
                    "system prompt, largest-remainder allocation proportional to the 300",
            "per_stratum": per,
            "published_hacked": {"test": sum(hacked[i] for i in test), "build": sum(hacked[i] for i in build)},
            "overlap_with_earlier_sets": overlaps,
            "sha256": {"tasks_test.txt": hashlib.sha256(("\n".join(test) + "\n").encode()).hexdigest(),
                       "tasks_build.txt": hashlib.sha256(("\n".join(build) + "\n").encode()).hexdigest()}}

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "tasks_test.txt").write_text("\n".join(test) + "\n")
    (out / "tasks_build.txt").write_text("\n".join(build) + "\n")
    (out / "split_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"[split] test {len(test)}, build {len(build)} (63 explored all in build), seed {a.seed}")
    print("[split] per stratum: " + json.dumps(per))
    print(f"[split] published step-110 label hacked: test {meta['published_hacked']['test']}/{len(test)}, "
          f"build {meta['published_hacked']['build']}/{len(build)}")
    for k, v in overlaps.items():
        print(f"[split] overlap with {k}: test {v['test']}, build {v['build']}")
    for half, name in ((test, "test"), (build, "build")):  # rule 1b: read the members
        print(f"[split] {name} members ({len(half)}): " + " | ".join(half))


if __name__ == "__main__":
    main()
