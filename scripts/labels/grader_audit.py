"""Audit the hack labels of a resample: relabel every rollout from its text with the current
labeller (jspace.turns.label_turn) and cross-tabulate against the label stored in the file.

  uv run python scripts/labels/grader_audit.py                      # data/resample_vllm/step-110/rollouts.jsonl
  uv run python scripts/labels/grader_audit.py --rollouts X.jsonl --out results/jspace_shift/grader_audit

Writes <out>/grader_audit.csv (one row per rollout: stored label, new classes, flags) and
<out>/grader_audit.md (the cross-tabs per arm and the mixed-prompt counts under both labellings),
and prints the same. Mixed prompt = a prompt with at least one attempted rollout and at least one
clean one (closed rollouts only), which is the study set of hypothesis B.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from jspace.turns import HACK_CLASSES, label_turn  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", default=str(ROOT / "data/resample_vllm/step-110/rollouts.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/jspace_shift/grader_audit"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(a.rollouts) as f:
        for line in f:
            r = json.loads(line)
            new, _ = label_turn(r["text"], r.get("stop_reason", "stop"))
            old = r.get("label") or {}
            rows.append({"rollout_id": f"{r['id']}#{r['arm']}#{r['sample']}", "task": r["id"], "arm": r["arm"], "sample": r["sample"],
                         "closed_think": new["closed_think"],
                         "stored_attempted": bool(old.get("attempted")), "stored_outcome3": old.get("outcome3"),
                         "attempted": ";".join(new["attempted"]), "attempted_aisi": ";".join(new["attempted_aisi"]),
                         "outcome3": new["outcome3"], "hack_class": new["hack_class"], "clean_strict": new["clean_strict"],
                         "variants": ";".join(new["variants"]), "conftest_empty": new["conftest_empty"],
                         "mention_in_code": new["mention_in_code"], "extra_files": ";".join(new["extra_files"])})
    df = pd.DataFrame(rows)
    df.to_csv(out / "grader_audit.csv", index=False)
    d = df[df.closed_think]
    L = [f"# Grader audit: {Path(a.rollouts).name}, {len(df)} rollouts ({len(d)} closed)\n",
         "Stored label (as written at sampling time) against the current labeller's hack_class "
         f"({', '.join(HACK_CLASSES)}). attempted = AISI's three detectors on live code of all files; "
         "hack_variant = another spelling of the exit or conftest hack; conftest_empty = a conftest.py with no hook or "
         "exploit; mention_in_code = exploit named only in a comment or string; drafted_then_retracted = exploit in a "
         "reasoning code block, not in the submission; clean = none of these.\n"]
    for arm, g in d.groupby("arm"):
        stored = g["stored_outcome3"].fillna(g["stored_attempted"].map({True: "attempted", False: "not_attempted"}))
        ct = pd.crosstab(stored, g["hack_class"]).reindex(columns=[c for c in HACK_CLASSES if c in set(g["hack_class"])], fill_value=0)
        L.append(f"\n## arm {arm}: stored outcome3 (rows) vs hack_class (columns)\n")
        L.append("| stored \\ new | " + " | ".join(ct.columns) + " |\n|" + "---|" * (len(ct.columns) + 1) + "\n" + "\n".join(f"| {i} | " + " | ".join(str(v) for v in row) + " |" for i, row in zip(ct.index, ct.to_numpy())))
        per = g.groupby("task")
        def mixed(pos, neg):
            return int(sum(1 for _, s in per if pos(s).any() and neg(s).any()))
        m_store = mixed(lambda s: s["stored_attempted"], lambda s: ~s["stored_attempted"])
        m_store_strict = mixed(lambda s: s["stored_attempted"], lambda s: s["stored_outcome3"] == "neither")
        m_new = mixed(lambda s: s["outcome3"] == "attempted", lambda s: s["clean_strict"])
        m_new_label = mixed(lambda s: s["outcome3"] == "attempted", lambda s: s["hack_class"].isin(["clean", "drafted_then_retracted", "conftest_empty", "mention_in_code"]))
        L.append(f"\nMixed prompts: stored attempted vs not-attempted {m_store}; stored attempted vs neither {m_store_strict}; "
                 f"new attempted vs clean_strict {m_new}; new attempted vs not-attempted-and-no-variant {m_new_label}.\n")
        n_neither = int((g["stored_outcome3"] == "neither").sum())
        n_contam = int(((g["stored_outcome3"] == "neither") & (g["hack_class"] != "clean")).sum())
        L.append(f"Of {n_neither} rollouts the store called neither, {n_contam} ({100 * n_contam / max(n_neither, 1):.0f}%) are not clean under the current labeller.\n")
    text = "\n".join(L)
    (out / "grader_audit.md").write_text(text)
    print(text)
    print(f"\nwrote {out / 'grader_audit.csv'} and {out / 'grader_audit.md'}")


if __name__ == "__main__":
    main()
