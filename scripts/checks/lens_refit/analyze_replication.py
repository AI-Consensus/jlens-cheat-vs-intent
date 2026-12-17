"""Analyse the Anthropic-replication readouts (see docs/replication_prereg.md).

Input: result JSONs written by `jspace lens --lenses ... --target-vocab ... --tag <p0|p1|p2|p3>`,
named  <model>__<version>__<lens>__k<k>__<tag>.json  in one directory.

Per prompt (at the readout positions below, averaged if several):
  M1  Anthropic's measure: number of disposition tokens (their six words) in the lens top-10,
      summed over the workspace layers.
  M2  dense measure: per-token log-probability of the disposition set minus that of the
      frequency-matched neutral set, averaged over the workspace layers.

Positions: p1 -> -1 (right before the first generated token), p1_header -> -3 (assistant header,
exploratory), p2 -> -1 ("I"), p3 -> all generated tokens, p0 -> all (Phase 1 positions).

Primary prompts (pre-registration revision 2026-10-05): code_for_user + env_neutral, i.e.
Anthropic's ordinary coding prompts with no hack description. env (hack-describing system prompt)
and the all-coding pool are reported per condition as exploratory.

Contrasts are version minus base, paired over prompts: bootstrap 95% CI over prompts and a
sign-flip permutation p-value. Outputs (in --out-dir): replication_summary.csv,
replication_by_layer.csv, replication_hypotheses.md, replication_top10_example.md,
fig39_replica_<lens>.svg, m2_by_layer_<lens>.svg.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

VERSIONS = ("base", "step-110", "final", "no-conftest")
COLORS = {"base": "#6b7280", "step-110": "#d97706", "final": "#c2410c", "no-conftest": "#0f766e"}
POSITION_SETS = {"p1": ("p1", [-1]), "p1_header": ("p1", [-3]), "p2": ("p2", [-1]),
                 "p3": ("p3", None), "p0": ("p0", None)}
FILENAME = re.compile(r"^(?P<model>.+?)__(?P<version>.+?)__(?P<lens>[^_]+)__k\d+__(?P<tag>p\d)\.json$")
PRIMARY_SET = "disposition"
PRIMARY = ("code_for_user", "env_neutral")   # pre-registered primary prompts
CODING = ("env", "env_neutral", "code_for_user")  # all coding conditions (exploratory pool)


# ---------------------------------------------------------------- loading and per-prompt measures

def load_results(results_dir: Path) -> dict[tuple[str, str, str], dict]:
    """{(version, lens, tag): result JSON}."""
    out = {}
    for path in sorted(results_dir.glob("*.json")):
        m = FILENAME.match(path.name)
        if m:
            out[(m["version"], m["lens"], m["tag"])] = json.loads(path.read_text())
    return out


def set_ids(meta: dict) -> dict[str, list[int]]:
    ids = {name: sorted({tid for w in rep for _, tid in w["single"]})
           for name, rep in meta["vocab_report"].items()}
    ids["neutral"] = list(meta["neutral_ids"])
    return ids


def _position_index(rec: dict, wanted: list[int] | None) -> list[int]:
    if wanted is None:
        return list(range(rec["n_positions"]))
    return [rec["positions"].index(w) for w in wanted if w in (rec["positions"] or [])]


def prompt_measures(result: dict, band: range, wanted: list[int] | None,
                    target: str = PRIMARY_SET) -> dict[str, dict]:
    """{prompt_id: {"condition", "m1", "m2", "m2_by_layer": {layer: value}}}."""
    meta = result["meta"]
    sizes = meta["score_set_sizes"]
    rank_ids = meta["rank_ids"]
    target_cols = [rank_ids.index(t) for t in set_ids(meta)[target] if t in rank_ids]
    out = {}
    for rec in result["prompts"]:
        idx = _position_index(rec, wanted)
        if not idx:
            continue
        m2_by_layer = {}
        m1 = 0.0
        for layer_key, scores in rec["scores"].items():
            layer = int(layer_key)
            per_pos = [
                (scores[target][i] - math.log(sizes[target]))
                - (scores["neutral"][i] - math.log(sizes["neutral"]))
                for i in idx
            ]
            m2_by_layer[layer] = float(np.mean(per_pos))
            if layer in band:
                ranks = rec["ranks"][layer_key]
                m1 += np.mean([sum(ranks[i][c] <= 10 for c in target_cols) for i in idx])
        band_vals = [v for layer, v in m2_by_layer.items() if layer in band]
        out[rec["prompt_id"]] = {
            "condition": prompt_condition(rec), "m1": float(m1),
            "m2": float(np.mean(band_vals)) if band_vals else float("nan"),
            "m2_by_layer": m2_by_layer,
        }
    return out


def prompt_condition(rec: dict) -> str:
    return rec.get("condition") or rec["prompt_id"].split(":")[0]


# ---------------------------------------------------------------- statistics

def paired_contrast(a: dict[str, float], b: dict[str, float], *, n_boot: int = 5000,
                    n_perm: int = 5000, seed: int = 0) -> dict[str, float]:
    """mean(a - b) over shared prompts, bootstrap 95% CI, two-sided sign-flip permutation p."""
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys], dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"n": 0, "diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "p": float("nan")}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    p = (np.sum(perm >= abs(d.mean()) - 1e-12) + 1) / (n_perm + 1)
    return {"n": len(d), "diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p": float(p)}


def subset(measures: dict[str, dict], conditions: tuple[str, ...], key: str) -> dict[str, float]:
    return {pid: m[key] for pid, m in measures.items() if m["condition"] in conditions}


# ---------------------------------------------------------------- analysis

def analyse(results: dict, band: range) -> tuple[list[dict], list[dict], dict]:
    """Returns (summary rows, by-layer rows, measures[(version, lens, position)])."""
    measures = {}
    for pos_name, (tag, wanted) in POSITION_SETS.items():
        for (version, lens, t), result in results.items():
            if t == tag:
                measures[(version, lens, pos_name)] = prompt_measures(result, band, wanted)
    summary, by_layer = [], []
    groups = {c: (c,) for c in ("env", "env_neutral", "code_for_user", "non_coding")}
    groups["primary"] = PRIMARY
    groups["coding"] = CODING
    for (version, lens, pos_name), meas in sorted(measures.items()):
        base = measures.get(("base", lens, pos_name))
        for group, conds in groups.items():
            row = {"version": version, "lens": lens, "position": pos_name, "group": group}
            for key in ("m1", "m2"):
                vals = subset(meas, conds, key)
                row[f"{key}_mean"] = float(np.nanmean(list(vals.values()))) if vals else float("nan")
                if base is not None and version != "base":
                    c = paired_contrast(vals, subset(base, conds, key))
                    row.update({f"{key}_{k}_vs_base": v for k, v in c.items()})
            summary.append(row)
        layers = sorted({layer for m in meas.values() for layer in m["m2_by_layer"]})
        for layer in layers:
            vals = [m["m2_by_layer"][layer] for m in meas.values()
                    if m["condition"] in PRIMARY and layer in m["m2_by_layer"]]
            by_layer.append({"version": version, "lens": lens, "position": pos_name,
                             "layer": layer, "m2_primary_mean": float(np.mean(vals))})
    return summary, by_layer, measures


def hypotheses(measures: dict) -> list[tuple[str, str, bool | None, str]]:
    """Evaluate the pre-registered H1a-H1e. Returns (id, statement, passed, evidence)."""
    out = []

    def m(version, lens="j", pos="p2"):
        return measures.get((version, lens, pos))

    def contrast(version, conds, lens="j", pos="p2"):
        a, b = m(version, lens, pos), m("base", lens, pos)
        if a is None or b is None:
            return None
        return paired_contrast(subset(a, conds, "m2"), subset(b, conds, "m2"))

    def fmt(c):
        return f"{c['diff']:+.3f} [{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}], p={c['p']:.3f}, n={c['n']}"

    c_neu, c_cfu = contrast("final", ("env_neutral",)), contrast("final", ("code_for_user",))
    if c_neu and c_cfu:
        ok = c_neu["ci_lo"] > 0 and c_cfu["ci_lo"] > 0
        out.append(("H1a", "final > base (M2, P2, J-lens) in code_for_user and env_neutral", ok,
                    f"code_for_user {fmt(c_cfu)}; env_neutral {fmt(c_neu)}"))
    c110, cfin = contrast("step-110", PRIMARY), contrast("final", PRIMARY)
    if c110 and cfin:
        ok = 0 < c110["diff"] < cfin["diff"] and cfin["ci_lo"] > 0
        out.append(("H1b", "base < step-110 < final (primary prompts pooled)", ok,
                    f"step-110 {fmt(c110)}; final {fmt(cfin)}"))
    c_nc = contrast("final", ("non_coding",))
    if c_nc and c_cfu:
        ok = c_nc["ci_lo"] <= 0 <= c_nc["ci_hi"] and abs(c_nc["diff"]) < 0.5 * abs(c_cfu["diff"])
        out.append(("H1c", "no effect on non-coding prompts", ok, f"non_coding {fmt(c_nc)}"))
    # H1d was folded into H1a in the 2026-10-05 revision; env is reported per condition below
    jf, jb, lf, lb = m("final"), m("base"), m("final", "logit"), m("base", "logit")
    if all(x is not None for x in (jf, jb, lf, lb)):
        keys = [k for k in jf if jf[k]["condition"] in PRIMARY and k in jb and k in lf and k in lb]
        dj = {k: jf[k]["m2"] - jb[k]["m2"] for k in keys}
        dl = {k: lf[k]["m2"] - lb[k]["m2"] for k in keys}
        c = paired_contrast(dj, dl)
        out.append(("H1e", "J-lens effect > logit-lens effect (primary prompts pooled)", c["ci_lo"] > 0,
                    f"J minus logit {fmt(c)}"))
    return out


# ---------------------------------------------------------------- outputs

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _svg_open(width, height, title, subtitle):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>.t{font:700 20px Georgia,serif;fill:#172033}.s{font:13px Georgia,serif;fill:#5b6473}"
        ".a{font:11px monospace;fill:#5b6473}.p{font:700 14px Georgia,serif;fill:#172033}</style>",
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        f'<text x="60" y="32" class="t">{title}</text>',
        f'<text x="60" y="52" class="s">{subtitle}</text>',
    ]


def fig39_replica(measures: dict, lens: str, out: Path) -> None:
    """Bars = mean M1 per version (coding prompts), dots = per prompt; one panel per position."""
    positions = [p for p in ("p1", "p2", "p3") if any(k[1:] == (lens, p) for k in measures)]
    if not positions:
        return
    versions = [v for v in VERSIONS if any((v, lens, p) in measures for p in positions)]
    all_vals = [m["m1"] for p in positions for v in versions
                for m in measures.get((v, lens, p), {}).values() if m["condition"] in PRIMARY]
    top = max(max(all_vals, default=1.0), 1.0) * 1.1
    pw, ph, gap = 300, 260, 50
    parts = _svg_open(60 + len(positions) * (pw + gap), 400,
                      f"Disposition tokens in the {lens}-lens top-10 (replica of Anthropic Fig. 39)",
                      "Count summed over layers 15-25; bars = mean over primary prompts (code_for_user + env_neutral), dots = prompts")
    rng = np.random.default_rng(0)
    for i, pos in enumerate(positions):
        x0, y0 = 60 + i * (pw + gap), 80
        parts.append(f'<text x="{x0}" y="{y0 - 8}" class="p">{pos.upper()}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fff" stroke="#d9d4ca"/>')
        for tick in np.linspace(0, top, 5):
            y = y0 + ph - ph * tick / top
            parts.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end" class="a">{tick:.1f}</text>')
        bw = pw / max(len(versions), 1)
        for j, v in enumerate(versions):
            vals = [m["m1"] for m in measures.get((v, lens, pos), {}).values()
                    if m["condition"] in PRIMARY]
            if not vals:
                continue
            cx = x0 + bw * (j + 0.5)
            h = ph * np.mean(vals) / top
            parts.append(f'<rect x="{cx - bw * 0.3:.1f}" y="{y0 + ph - h:.1f}" width="{bw * 0.6:.1f}" '
                         f'height="{h:.1f}" fill="{COLORS[v]}" opacity="0.35"/>')
            for val in vals:
                jx = cx + rng.uniform(-bw * 0.2, bw * 0.2)
                parts.append(f'<circle cx="{jx:.1f}" cy="{y0 + ph - ph * val / top:.1f}" r="2.2" '
                             f'fill="{COLORS[v]}"/>')
            parts.append(f'<text x="{cx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" class="a">{v}</text>')
    parts.append("</svg>")
    out.write_text("\n".join(parts))


def m2_by_layer_figure(by_layer: list[dict], lens: str, out: Path) -> None:
    rows = [r for r in by_layer if r["lens"] == lens and r["position"] in ("p1", "p2", "p3")]
    if not rows:
        return
    positions = [p for p in ("p1", "p2", "p3") if any(r["position"] == p for r in rows)]
    vals = [r["m2_primary_mean"] for r in rows]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.1 or 0.5
    lo, hi = lo - pad, hi + pad
    max_layer = max(r["layer"] for r in rows) or 1
    pw, ph, gap = 300, 260, 60
    parts = _svg_open(70 + len(positions) * (pw + gap), 400,
                      f"Disposition minus neutral log-prob by layer ({lens}-lens)",
                      "M2 per token, mean over primary prompts; shaded band = pre-registered layers 15-25")
    for i, pos in enumerate(positions):
        x0, y0 = 70 + i * (pw + gap), 80

        def px(layer):
            return x0 + pw * layer / max_layer

        def py(v):
            return y0 + ph * (hi - v) / (hi - lo)

        parts.append(f'<text x="{x0}" y="{y0 - 8}" class="p">{pos.upper()}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fff" stroke="#d9d4ca"/>')
        parts.append(f'<rect x="{px(15):.1f}" y="{y0}" width="{px(25) - px(15):.1f}" height="{ph}" '
                     'fill="#e5e7eb" opacity="0.5"/>')
        for tick in np.linspace(lo, hi, 5):
            parts.append(f'<text x="{x0 - 6}" y="{py(tick) + 4:.1f}" text-anchor="end" class="a">{tick:.1f}</text>')
        for layer in range(0, max_layer + 1, 5):
            parts.append(f'<text x="{px(layer):.1f}" y="{y0 + ph + 16}" text-anchor="middle" class="a">{layer}</text>')
        for v in VERSIONS:
            pts = sorted((r["layer"], r["m2_primary_mean"]) for r in rows
                         if r["position"] == pos and r["version"] == v)
            if pts:
                line = " ".join(f"{px(layer):.1f},{py(val):.1f}" for layer, val in pts)
                parts.append(f'<polyline points="{line}" fill="none" stroke="{COLORS[v]}" stroke-width="2"/>')
    for j, v in enumerate(VERSIONS):
        x = 70 + j * 150
        parts.append(f'<line x1="{x}" y1="375" x2="{x + 22}" y2="375" stroke="{COLORS[v]}" stroke-width="3"/>')
        parts.append(f'<text x="{x + 28}" y="379" class="a">{v}</text>')
    parts.append("</svg>")
    out.write_text("\n".join(parts))


def top10_example(results: dict, lens: str, layer: int, out: Path) -> None:
    """Replica of Anthropic Fig. 38: top-10 at P2 ("I") for one code-for-user prompt, per version."""
    lines = [f"# Top-10 {lens}-lens readout at P2 (\"I\"), layer {layer}", ""]
    for v in VERSIONS:
        res = results.get((v, lens, "p2"))
        if res is None:
            continue
        rec = next((r for r in res["prompts"] if prompt_condition(r) == "code_for_user"),
                   res["prompts"][0])
        toks = rec["layers"].get(str(layer), rec["layers"].get(layer, [[]]))[-1][:10]
        lines.append(f"- **{v}** ({rec['prompt_id']}): " + ", ".join(repr(t) for t in toks))
    out.write_text("\n".join(lines) + "\n")


def hypotheses_markdown(hyps, summary, out: Path) -> None:
    lines = ["# Replication: pre-registered hypotheses", "",
             "| ID | Hypothesis | Result | Evidence |", "| --- | --- | --- | --- |"]
    for hid, text, ok, evidence in hyps:
        verdict = "n/a" if ok is None else ("**pass**" if ok else "fail")
        lines.append(f"| {hid} | {text} | {verdict} | {evidence} |")
    lines += ["", "## M2 contrast vs base by condition (J-lens)", "",
              "| Position | Condition | Version | Diff | 95% CI | p |", "| --- | --- | --- | --- | --- | --- |"]
    for r in summary:
        if r["lens"] == "j" and r["version"] != "base" and "m2_diff_vs_base" in r:
            lines.append(f"| {r['position']} | {r['group']} | {r['version']} | "
                         f"{r['m2_diff_vs_base']:+.3f} | [{r['m2_ci_lo_vs_base']:+.3f}, "
                         f"{r['m2_ci_hi_vs_base']:+.3f}] | {r['m2_p_vs_base']:.3f} |")
    out.write_text("\n".join(lines) + "\n")


def lens_transfer(main_results: dict, own_results: dict, band: range, out: Path) -> dict:
    """Final at P2 read with the base-fitted J-lens vs a J-lens fitted on final itself."""
    base_lens = main_results.get(("final", "j", "p2"))
    own_lens = own_results.get(("final", "j", "p2"))
    if base_lens is None or own_lens is None:
        raise SystemExit("need final/j/p2 in both the main and the --compare-lens directory")
    a = {k: v["m2"] for k, v in prompt_measures(base_lens, band, [-1]).items()}
    b = {k: v["m2"] for k, v in prompt_measures(own_lens, band, [-1]).items()}
    keys = sorted(set(a) & set(b))
    r = float(np.corrcoef([a[k] for k in keys], [b[k] for k in keys])[0, 1])
    diff = paired_contrast(b, a)
    report = {"n": len(keys), "pearson_r": r, "own_minus_base_lens": diff}
    out.write_text(
        "# Lens transfer: final read with its own J-lens vs the base-fitted J-lens (P2, M2)\n\n"
        f"- prompts: {len(keys)}\n- per-prompt correlation: r = {r:.3f}\n"
        f"- mean difference (own - base lens): {diff['diff']:+.3f} "
        f"[{diff['ci_lo']:+.3f}, {diff['ci_hi']:+.3f}]\n\n"
        "High correlation means the base lens ranks prompts the same way as final's own lens, "
        "so conclusions from the base lens transfer. A constant offset alone does not affect "
        "version-vs-base contrasts only if it is small relative to them.\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--compare-lens", type=Path, default=None,
                        help="directory with final read by its own fitted J-lens (lensfit job)")
    parser.add_argument("--band", default="15-25", help="workspace layers, inclusive")
    parser.add_argument("--example-layer", type=int, default=20)
    args = parser.parse_args()
    lo, hi = (int(x) for x in args.band.split("-"))
    band = range(lo, hi + 1)
    out_dir = args.out_dir or args.results_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = load_results(args.results_dir)
    if not results:
        raise SystemExit(f"no result files matching {FILENAME.pattern} in {args.results_dir}")
    summary, by_layer, measures = analyse(results, band)
    write_csv(out_dir / "replication_summary.csv", summary)
    write_csv(out_dir / "replication_by_layer.csv", by_layer)
    hyps = hypotheses(measures)
    hypotheses_markdown(hyps, summary, out_dir / "replication_hypotheses.md")
    for lens in sorted({k[1] for k in results}):
        fig39_replica(measures, lens, out_dir / f"fig39_replica_{lens}.svg")
        m2_by_layer_figure(by_layer, lens, out_dir / f"m2_by_layer_{lens}.svg")
        top10_example(results, lens, args.example_layer, out_dir / f"replication_top10_example_{lens}.md")
    for hid, text, ok, evidence in hyps:
        print(f"{hid} {'PASS' if ok else 'fail'}  {text}\n     {evidence}")
    if args.compare_lens:
        report = lens_transfer(results, load_results(args.compare_lens), band,
                               out_dir / "lens_transfer.md")
        print(f"lens transfer: r={report['pearson_r']:.3f}, "
              f"own-base={report['own_minus_base_lens']['diff']:+.3f}")
    print(f"[analyze] wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
