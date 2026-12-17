#!/usr/bin/env python3
"""Test 1 analysis: does the base-fitted J-lens transfer to `final`? (laptop, no GPU)

Reads P2 results (pre-registered position: prefilled "I") for base and final under three lenses:
  published  results/replication/qwen3.5-9b__<v>__j__k25__p2.json        (Blank et al., fit on base)
  base_full  results/replication/lensfit/base_full/qwen3.5-9b__<v>__j__k25__p2.json   (ours, base)
  final_full results/replication/lensfit/final_full/qwen3.5-9b__<v>__j__k25__p2.json  (ours, final)

and reports, on the pre-registered measure M2 (disposition minus neutral per-token log-prob,
layers 15-25):
  1. recipe check: base read with the published lens vs our base lens (same model, same recipe
     intended: should agree closely);
  2. transfer: each model read with our base lens vs our final lens;
  3. the replication's contrast final - base, with both versions read by one lens vs each read by
     its own lens. If the own-lens contrast differs from the same-lens contrast, the
     base-lens results were a lens artefact.

Writes results/replication/lensfit/lens_transfer.{md,csv} and lens_transfer_by_layer.csv.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[1:1] = [str(d) for d in sorted((REPO / "scripts").rglob("*")) if d.is_dir() and d.name != "__pycache__"]
from analyze_replication import paired_contrast, prompt_measures  # noqa: E402

RES = REPO / "results/replication"
OUT = RES / "lensfit"
BAND = range(15, 26)
GROUPS = {"code_for_user": ("code_for_user",), "env_neutral": ("env_neutral",),
          "primary": ("code_for_user", "env_neutral"), "env": ("env",),
          "non_coding": ("non_coding",), "all": ("code_for_user", "env_neutral", "env", "non_coding")}
FILE = "qwen3.5-9b__{v}__j__k25__p2.json"


def load(lens: str, version: str) -> dict | None:
    import json

    path = (RES if lens == "published" else OUT / lens) / FILE.format(v=version)
    return json.loads(path.read_text()) if path.exists() else None


def measures(lens: str, version: str) -> dict:
    r = load(lens, version)
    if r is None:
        raise SystemExit(f"missing P2 result: lens={lens} version={version}")
    return prompt_measures(r, BAND, [-1])


def m2(ms: dict, conds: tuple[str, ...]) -> dict[str, float]:
    return {k: v["m2"] for k, v in ms.items() if v["condition"] in conds}


def corr(a: dict, b: dict) -> float:
    keys = sorted(set(a) & set(b))
    return float(np.corrcoef([a[k] for k in keys], [b[k] for k in keys])[0, 1])


def fmt(c: dict) -> str:
    return f"{c['diff']:+.3f} [{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}], p={c['p']:.3f}, n={c['n']}"


def main() -> None:
    M = {(lens, v): measures(lens, v) for lens in ("published", "base_full", "final_full")
         for v in ("base", "final")}
    rows, md = [], ["# Test 1: does the base-fitted J-lens transfer to `final`?", "",
                    "Measure: M2 at P2 (prefilled \"I\"), layers 15-25, disposition minus neutral "
                    "per-token log-prob. Paired over prompts; bootstrap 95% CI; sign-flip p.", ""]

    md += ["## 1. Agreement between lenses on the same model", "",
           "| Model | Lens A | Lens B | r (per prompt, all 120) | mean(B - A) |", "|---|---|---|---|---|"]
    for v, a, b in [("base", "published", "base_full"), ("final", "published", "base_full"),
                    ("base", "base_full", "final_full"), ("final", "base_full", "final_full")]:
        x, y = m2(M[(a, v)], GROUPS["all"]), m2(M[(b, v)], GROUPS["all"])
        c = paired_contrast(y, x)
        md.append(f"| {v} | {a} | {b} | {corr(x, y):.3f} | {fmt(c)} |")
        rows.append({"section": "agreement", "model": v, "lens_a": a, "lens_b": b,
                     "r": corr(x, y), **c})

    md += ["", "## 2. The replication contrast, final - base", "",
           "| Group | Published lens, both | Our base lens, both | Own lens each (final by final lens, base by base lens) | Own minus same-lens |",
           "|---|---|---|---|---|"]
    for g, conds in GROUPS.items():
        pub = paired_contrast(m2(M[("published", "final")], conds), m2(M[("published", "base")], conds))
        same = paired_contrast(m2(M[("base_full", "final")], conds), m2(M[("base_full", "base")], conds))
        own = paired_contrast(m2(M[("final_full", "final")], conds), m2(M[("base_full", "base")], conds))
        # own - same = final read by final lens minus final read by base lens (base terms cancel)
        delta = paired_contrast(m2(M[("final_full", "final")], conds), m2(M[("base_full", "final")], conds))
        md.append(f"| {g} | {fmt(pub)} | {fmt(same)} | {fmt(own)} | {fmt(delta)} |")
        for name, c in (("published_both", pub), ("base_lens_both", same), ("own_lens_each", own),
                        ("own_minus_same", delta)):
            rows.append({"section": "contrast", "model": g, "lens_a": name, "lens_b": "", "r": "", **c})

    # per-layer: final - base, primary prompts, for the three lens choices
    by_layer = []
    for layer in range(31):
        row = {"layer": layer}
        for name, lf, lb in (("published_both", "published", "published"),
                             ("base_lens_both", "base_full", "base_full"),
                             ("own_lens_each", "final_full", "base_full")):
            f = {k: v["m2_by_layer"][layer] for k, v in M[(lf, "final")].items()
                 if v["condition"] in GROUPS["primary"] and layer in v["m2_by_layer"]}
            b = {k: v["m2_by_layer"][layer] for k, v in M[(lb, "base")].items()
                 if v["condition"] in GROUPS["primary"] and layer in v["m2_by_layer"]}
            keys = sorted(set(f) & set(b))
            row[name] = float(np.mean([f[k] - b[k] for k in keys])) if keys else float("nan")
        by_layer.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lens_transfer.md").write_text("\n".join(md) + "\n")
    for path, data in ((OUT / "lens_transfer.csv", rows), (OUT / "lens_transfer_by_layer.csv", by_layer)):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print("\n".join(md))


if __name__ == "__main__":
    main()
