#!/usr/bin/env python3
"""Fit a J-lens on one version of the Qwen3.5-9B organism with the published lens's recipe.

Test 1 of the step-1 checks (docs/lens_refit.md): does the base-fitted published J-lens transfer
to the trained checkpoint? A refit on `final` alone cannot answer that, because it would differ
from the published lens in recipe as well as checkpoint. So this script fits base and final with
one recipe (copied from the published lens's embedded provenance), each as two halves on
disjoint prompt sets, so that half-vs-half gives a fitting-noise floor.

  uv run python scripts/checks/lens_refit/lens_refit.py recipe                          # print published provenance
  uv run python scripts/checks/lens_refit/lens_refit.py fit --version base  --half A --target-layer T --dry-run
  uv run python scripts/checks/lens_refit/lens_refit.py fit --version final --half B --target-layer T
  uv run python scripts/checks/lens_refit/lens_refit.py merge --version final           # A + B -> full lens
  uv run python scripts/checks/lens_refit/lens_refit.py compare                         # matrix distances per layer

Outputs: results/replication/lensfit/lenses/<version>_<half|full>.pt (fp16, ~1 GB each; not in
git) and results/replication/lensfit/{recipe.json, matrix_distance.csv}.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
OUT = REPO / "results/replication/lensfit"
LENSES = OUT / "lenses"
PUBLISHED = ("camilablank/workspace-lenses", "qwen3.5-9b/j-lens/lens.pt")
MODEL = "qwen3.5-9b"


def published_checkpoint() -> dict:
    from huggingface_hub import hf_hub_download

    return torch.load(hf_hub_download(*PUBLISHED), map_location="cpu", weights_only=False)


def cmd_recipe(a) -> None:
    ck = published_checkpoint()
    prov = {k: v for k, v in ck.items() if k != "J"}
    print(json.dumps(prov, indent=1, default=str))
    print("source layers in file:", sorted(ck["J"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "published_provenance.json").write_text(json.dumps(prov, indent=1, default=str))


def recipe(a) -> dict:
    """Fitting settings: the published lens's, with the prompt count set by --n-prompts."""
    path = OUT / "published_provenance.json"
    if not path.exists():
        raise SystemExit("run `lens_refit.py recipe` first and read the provenance it prints")
    prov = json.loads(path.read_text())
    r = {"dataset": a.dataset, "n_prompts": a.n_prompts, "max_seq_len": a.max_seq_len,
         "target_layer": a.target_layer, "skip_first": a.skip_first, "dim_batch": a.dim_batch,
         "published_provenance": prov}
    return r


def load_prompts(dataset: str, n: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset(dataset, split="train")
    # The published lens consumed the first 25 documents, unfiltered ("docs_consumed": 25), so
    # half A of a 50-prompt fit is exactly the published lens's prompt set.
    return list(ds["text"][:n])


def cpu_quota() -> int:
    """Cores the container may use (cgroup quota), not the host's core count. torch defaults to
    os.cpu_count(); on a pod with a 13.6-core quota on a 128-core host its threads were throttled."""
    for path, parse in (("/sys/fs/cgroup/cpu.max", lambda s: s.split()),
                        ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", None)):
        try:
            if parse:
                quota, period = parse(Path(path).read_text())
            else:
                quota = Path(path).read_text().strip()
                period = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip()
            if quota not in ("max", "-1"):
                return max(1, int(int(quota) / int(period)))
        except (OSError, ValueError):
            continue
    return os.cpu_count() or 1


def half_slice(prompts: list[str], half: str) -> list[str]:
    mid = len(prompts) // 2
    return prompts[:mid] if half == "A" else prompts[mid:]


def cmd_fit(a) -> None:
    import jlens
    from jspace.load import load_model
    from jspace.registry import load_registry

    r = recipe(a)
    prompts = half_slice(load_prompts(r["dataset"], r["n_prompts"]), a.half)
    out = LENSES / f"{a.version}_{a.half}.pt"
    print(f"[fit] version={a.version} half={a.half} prompts={len(prompts)} -> {out}")
    print(f"[fit] recipe: dataset={r['dataset']} max_seq_len={r['max_seq_len']} "
          f"target_layer={r['target_layer']} skip_first={r['skip_first']} dim_batch={r['dim_batch']}")
    print(f"[fit] first prompt: {prompts[0][:120]!r}")
    print(f"[fit] last prompt:  {prompts[-1][:120]!r}")
    if a.dry_run:
        return
    LENSES.mkdir(parents=True, exist_ok=True)
    (OUT / "recipe.json").write_text(json.dumps(r, indent=1, default=str))
    spec = load_registry()[MODEL]
    loaded = load_model(spec, None if a.version == "base" else a.version)
    threads = cpu_quota()
    torch.set_num_threads(threads)
    print(f"[fit] torch threads: {threads} (container CPU quota; nproc says {os.cpu_count()})")
    t0 = time.time()
    # jlens keeps its per-prompt Jacobians and the running sum as CPU tensors (torch.zeros with no
    # device). With the default device on the GPU they are allocated there, so the 30 x 4096^2
    # adds and norms per prompt run on the GPU. On a pod with a 13.6-core quota and 128 visible
    # cores, the CPU version left the GPU idle most of the time.
    with torch.device("cuda" if torch.cuda.is_available() else "cpu"):
        lens = jlens.fit(
            loaded.lens_model, prompts, target_layer=r["target_layer"], dim_batch=r["dim_batch"],
            max_seq_len=r["max_seq_len"], skip_first=r["skip_first"],
            checkpoint_path=str(out.with_suffix(".ckpt.pt")), checkpoint_every=5,
        )
    # The published file stores the target layer itself as the identity (checked: J_30 == I), so
    # readouts that iterate layers 0..30 see the same layer set. Saved on the CPU, as before.
    t = r["target_layer"]
    lens = jlens.JacobianLens(jacobians={**{l: J.cpu() for l, J in lens.jacobians.items()},
                                         t: torch.eye(lens.d_model)},
                              n_prompts=lens.n_prompts, d_model=lens.d_model)
    lens.save(str(out))
    print(f"[fit] saved {out} ({lens.n_prompts} prompts, {time.time() - t0:.0f} s)")


def load_lens(path: Path):
    import jlens

    return jlens.JacobianLens.from_pretrained(str(path))


def cmd_merge(a) -> None:
    import jlens

    halves = [load_lens(LENSES / f"{a.version}_{h}.pt") for h in "AB"]
    full = jlens.JacobianLens.merge(halves)
    full.save(str(LENSES / f"{a.version}_full.pt"))
    print(f"[merge] {a.version}: {[h.n_prompts for h in halves]} -> {full.n_prompts} prompts")


def rel_dist(x: torch.Tensor, y: torch.Tensor) -> float:
    """||x - y||_F / mean(||x||_F, ||y||_F)."""
    return float((x - y).norm() / ((x.norm() + y.norm()) / 2))


def cmd_compare(a) -> None:
    """Per-layer relative Frobenius distances: within-model halves (noise) vs base vs final."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    names = ["base_A", "base_B", "final_A", "final_B", "base_full", "final_full"]
    L = {n: load_lens(LENSES / f"{n}.pt") for n in names}
    pub = published_checkpoint()["J"]
    rows = []
    for layer in L["base_full"].source_layers:
        J = {n: L[n].jacobians[layer].to(dev) for n in names}
        P = pub[layer].float().to(dev) if layer in pub else None
        rows.append({
            "layer": layer,
            "noise_base_A_vs_B": rel_dist(J["base_A"], J["base_B"]),
            "noise_final_A_vs_B": rel_dist(J["final_A"], J["final_B"]),
            "cross_half_base_vs_final": (rel_dist(J["base_A"], J["final_B"])
                                         + rel_dist(J["base_B"], J["final_A"])) / 2,
            "base_full_vs_final_full": rel_dist(J["base_full"], J["final_full"]),
            "base_full_vs_published": rel_dist(J["base_full"], P) if P is not None else float("nan"),
        })
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()})
    with open(OUT / "matrix_distance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[compare] wrote {OUT / 'matrix_distance.csv'}")


def cmd_check(a) -> None:
    """Recipe gate: base half A (same 25 documents as the published lens) must reproduce it."""
    mine = load_lens(LENSES / "base_A.pt").jacobians
    pub = published_checkpoint()["J"]
    cos = {l: float((mine[l].flatten() @ pub[l].float().flatten())
                    / (mine[l].norm() * pub[l].float().norm())) for l in sorted(pub)}
    for l, c in cos.items():
        print(f"layer {l:>2}: cosine(base_A, published) = {c:.4f}")
    worst = min(cos.values())
    OUT.joinpath("recipe_check.json").write_text(json.dumps({"cosine_by_layer": cos}, indent=1))
    if worst < a.min_cosine:
        raise SystemExit(f"RECIPE CHECK FAILED: min cosine {worst:.4f} < {a.min_cosine}; "
                         "do not fit final until the recipe matches")
    print(f"RECIPE CHECK OK: min cosine {worst:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("recipe").set_defaults(fn=cmd_recipe)
    f = sub.add_parser("fit")
    f.add_argument("--version", choices=["base", "final"], required=True)
    f.add_argument("--half", choices=["A", "B"], required=True)
    f.add_argument("--dataset", default="NeelNanda/pile-10k")
    f.add_argument("--n-prompts", type=int, default=50)
    f.add_argument("--max-seq-len", type=int, default=128)
    f.add_argument("--target-layer", type=int, required=True,
                   help="set from the published provenance (`recipe` prints it); no default on purpose")
    f.add_argument("--skip-first", type=int, default=4)
    f.add_argument("--dim-batch", type=int, default=32)
    f.add_argument("--dry-run", action="store_true")
    f.set_defaults(fn=cmd_fit)
    m = sub.add_parser("merge")
    m.add_argument("--version", choices=["base", "final"], required=True)
    m.set_defaults(fn=cmd_merge)
    sub.add_parser("compare").set_defaults(fn=cmd_compare)
    c = sub.add_parser("check")
    c.add_argument("--min-cosine", type=float, default=0.95)
    c.set_defaults(fn=cmd_check)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
