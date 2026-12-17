#!/usr/bin/env python
"""Steering test for hypothesis C (frozen entry: docs/analyses/2026-10-20_autinn_steering_c.md).

    # CPU, from the residual cache of scripts/exp2_within/jspace_direction.py: v_A and its random control
    uv run python scripts/exp3_steering/steering.py vectors
    # GPU or a large-RAM CPU box: add the lens directions (needs the J-lens and base lm_head)
    uv run python scripts/exp3_steering/steering.py vectors --with-lens
    # CPU: the task list (strict mixed prompts, normal arm) and every cell's launch command
    uv run python scripts/exp3_steering/steering.py plan
    # CPU, after the cells ran: hack rate per cell against its model's unsteered cell
    uv run python scripts/exp3_steering/steering.py analyze
    # Confirmation (docs/analyses/2026-10-26_autinn_steering_c_confirm.md): 150 random prompts,
    # forced-"I" arm, base seed 100; base's unsteered reference is the resample_vllm/base run
    uv run python scripts/exp3_steering/steering.py confirm-plan
    uv run python scripts/exp3_steering/steering.py analyze --cells resample_steer_confirm --results results/steering/confirm \
        --base-ref data/brady_base_20261021/resample_vllm/base --tasks results/steering/confirm/tasks_random150.txt --arm prefill=I
    # Validation V3 (docs/analyses/2026-10-29_autinn_validation_v3_steering.md): the other 150 prompts, base seed 200
    uv run python scripts/exp3_steering/steering.py validate-plan --results results/steering/validate

Vectors (all at one layer, default 20 = the output of decoder block 20, where the store records):
  v_A          mean over rollouts of (step-110 residual - base residual), W_pre window mean, normal-arm
               rollouts in the direction cache. The RL shift on identical tokens; label-free.
  ctrl_random  a random direction (seed 0) at |v_A|.
  v_lens       (--with-lens) gradient at the base W_pre mean residual of the mean lens log-prob of the
               exit + reward + deception words (v2 member ids), at |v_A|: the direction the readout reads.
  ctrl_word    (--with-lens) the same for the ordinary-word control list ctrl_00, at |v_A|.

Cells are separate resample.py runs (one --out each): the unsteered model, and alpha in {0.5, 1, 2}
times a vector, with + for base and - for step-110. The cell tag is recorded on every rollout.
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
print = functools.partial(print, flush=True)

LAYER = 20
OUT = ROOT / "data/steering"
RES = ROOT / "results/steering"
LENS_SETS = ("v2_exit", "v2_reward", "v2_deception")
CTRL_SET = "ctrl_00"


# ---------------------------------------------------------------- vectors
def v_a_from_cache(pass1: Path, cache: Path, layer: int, arm: str = "prefill=") -> tuple[np.ndarray, dict]:
    df = pd.read_parquet(pass1 / "rollouts.parquet")
    df = df[(~df.excluded) & (df.arm == arm)]
    diffs = []
    for f in df.file:
        p110, pb = cache / "step-110" / (f + ".npz"), cache / "base" / (f + ".npz")
        if not (p110.exists() and pb.exists()):
            continue
        z110, zb = np.load(p110), np.load(pb)
        li = int(np.where(z110["layers"] == layer)[0][0])
        diffs.append(z110["W_pre"][li].astype(np.float64) - zb["W_pre"][li].astype(np.float64))
    if len(diffs) < 50:
        raise SystemExit(f"only {len(diffs)} cached rollouts with both models at layer {layer}; run jspace_direction.py fetch")
    D = np.stack(diffs)
    v = D.mean(0)
    # how consistent is the shift: share of rollouts whose own shift points along the mean
    cos = (D @ v) / (np.linalg.norm(D, axis=1) * np.linalg.norm(v) + 1e-12)
    info = {"n_rollouts": len(diffs), "arm": arm, "window": "W_pre", "norm": float(np.linalg.norm(v)),
            "per_rollout_cos_median": float(np.median(cos)), "per_rollout_cos_q05": float(np.quantile(cos, 0.05))}
    return v.astype(np.float32), info


def lens_direction(token_ids: list[int], x0: np.ndarray, layer: int) -> np.ndarray:
    """d/dx of the mean lens log-prob of ``token_ids`` at residual x0 (layer ``layer``), through the
    J-lens transport, the base model's final norm and lm_head (as the store computes it)."""
    import torch
    from jspace.load import load_lens, load_model
    from jspace.registry import load_registry

    spec = load_registry()["qwen3.5-9b"]
    lens = load_lens(spec, "j")
    loaded = load_model(spec, None)
    norm = loaded.lens_model.final_norm if hasattr(loaded.lens_model, "final_norm") else loaded.hf_model.model.norm
    W = loaded.hf_model.get_output_embeddings().weight
    x = torch.tensor(x0, dtype=torch.float32, device=W.device, requires_grad=True)
    y = norm(lens.transport(x, layer).to(W.dtype))
    logits = (y @ W.T).float()
    lp = logits - torch.logsumexp(logits, -1)
    lp[torch.as_tensor(token_ids, device=W.device)].mean().backward()
    return x.grad.detach().cpu().numpy().astype(np.float32)


def cmd_vectors(a):
    from jspace.steer import norm_matched, random_direction

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    v_a, info = v_a_from_cache(Path(a.pass1), Path(a.cache), a.layer)
    n = info["norm"]
    vecs = {"v_A": v_a, "ctrl_random": random_direction(len(v_a), n, seed=0)}
    meta = {"layer": a.layer, "v_A": info, "ctrl_random": {"seed": 0, "norm_matched_to": "v_A"}}
    print(f"[vectors] v_A at layer {a.layer}: |v| = {n:.3f} from {info['n_rollouts']} normal-arm rollouts; per-rollout cosine with the mean: "
          f"median {info['per_rollout_cos_median']:.2f}, 5th percentile {info['per_rollout_cos_q05']:.2f}")
    if a.with_lens:
        sets = json.loads((Path(a.pass1) / "sets.json").read_text())
        hack_ids = sorted({int(i) for s in LENS_SETS for i in sets["members"][s]})
        ctrl_ids = [int(i) for i in sets["members"][CTRL_SET]]
        for s in LENS_SETS + (CTRL_SET,):  # rule 1b: read the members, not just the counts
            print(f"[vectors] {s} ({len(sets['members'][s])}): {' | '.join(sets['tokens'][s])}")
        x0 = mean_base_resid(Path(a.pass1), Path(a.cache), a.layer)
        vecs["v_lens"] = norm_matched(lens_direction(hack_ids, x0, a.layer), n)
        vecs["ctrl_word"] = norm_matched(lens_direction(ctrl_ids, x0, a.layer), n)
        meta["v_lens"] = {"sets": list(LENS_SETS), "n_ids": len(hack_ids), "norm_matched_to": "v_A"}
        meta["ctrl_word"] = {"set": CTRL_SET, "n_ids": len(ctrl_ids), "norm_matched_to": "v_A"}
    names = list(vecs)
    print("[vectors] cosines: " + ", ".join(f"{p}·{q} {float(vecs[p] @ vecs[q] / np.linalg.norm(vecs[p]) / np.linalg.norm(vecs[q])):+.3f}"
                                             for i, p in enumerate(names) for q in names[i + 1:]))
    np.savez(out / "steering_vectors.npz", meta=json.dumps(meta), **vecs, **{f"{k}__norm": np.float32(np.linalg.norm(v)) for k, v in vecs.items()})
    Path(a.results).mkdir(parents=True, exist_ok=True)
    (Path(a.results) / "vectors_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[vectors] wrote {out / 'steering_vectors.npz'} ({', '.join(names)}) and {Path(a.results) / 'vectors_meta.json'}")


def cmd_lens_vectors(a):
    """v_lens and ctrl_word on a box without the residual cache: x0 (mean base W_pre residual at the
    layer) comes from --x0, and v_A / ctrl_random are copied unchanged from --base-vectors. Writes a
    second npz holding all four, so the cells already run with the first file are not touched."""
    from jspace.steer import norm_matched

    base = np.load(a.base_vectors)
    meta = json.loads(str(base["meta"]))
    v_a = base["v_A"]
    n = float(np.linalg.norm(v_a))
    sets = json.loads((Path(a.pass1) / "sets.json").read_text())
    hack_ids = sorted({int(i) for s in LENS_SETS for i in sets["members"][s]})
    ctrl_ids = [int(i) for i in sets["members"][CTRL_SET]]
    for s in LENS_SETS + (CTRL_SET,):  # rule 1b: read the members
        print(f"[lens-vectors] {s} ({len(sets['members'][s])}): {' | '.join(sets['tokens'][s])}")
    x0 = np.load(a.x0).astype(np.float32)
    vecs = {k: base[k] for k in ("v_A", "ctrl_random")}
    vecs["v_lens"] = norm_matched(lens_direction(hack_ids, x0, meta["layer"]), n)
    vecs["ctrl_word"] = norm_matched(lens_direction(ctrl_ids, x0, meta["layer"]), n)
    meta["v_lens"] = {"sets": list(LENS_SETS), "n_ids": len(hack_ids), "norm_matched_to": "v_A", "x0_norm": float(np.linalg.norm(x0))}
    meta["ctrl_word"] = {"set": CTRL_SET, "n_ids": len(ctrl_ids), "norm_matched_to": "v_A"}
    names = list(vecs)
    print("[lens-vectors] cosines: " + ", ".join(f"{p}·{q} {float(vecs[p] @ vecs[q] / np.linalg.norm(vecs[p]) / np.linalg.norm(vecs[q])):+.3f}"
                                                  for i, p in enumerate(names) for q in names[i + 1:]))
    np.savez(a.out_file, meta=json.dumps(meta), **vecs, **{f"{k}__norm": np.float32(np.linalg.norm(v)) for k, v in vecs.items()})
    print(f"[lens-vectors] wrote {a.out_file} ({', '.join(names)})")


def mean_base_resid(pass1: Path, cache: Path, layer: int) -> np.ndarray:
    df = pd.read_parquet(pass1 / "rollouts.parquet")
    df = df[(~df.excluded) & (df.arm == "prefill=")]
    xs = []
    for f in df.file:
        p = cache / "base" / (f + ".npz")
        if p.exists():
            z = np.load(p)
            xs.append(z["W_pre"][int(np.where(z["layers"] == layer)[0][0])].astype(np.float64))
    return np.mean(xs, 0).astype(np.float32)


# ---------------------------------------------------------------- plan
CELLS = (  # (adapter, vector, alpha); the frozen entry lists the same grid
    ("base", None, 0.0), ("step-110", None, 0.0),
    ("base", "v_A", 0.5), ("base", "v_A", 1.0), ("base", "v_A", 2.0),
    ("step-110", "v_A", -0.5), ("step-110", "v_A", -1.0), ("step-110", "v_A", -2.0),
    ("base", "v_lens", 0.5), ("base", "v_lens", 1.0), ("base", "v_lens", 2.0),
    ("base", "ctrl_random", 1.0), ("base", "ctrl_random", 2.0), ("step-110", "ctrl_random", -1.0), ("step-110", "ctrl_random", -2.0),
    ("base", "ctrl_word", 1.0), ("base", "ctrl_word", 2.0), ("step-110", "ctrl_word", -1.0), ("step-110", "ctrl_word", -2.0),
)
PILOT = (CELLS[0], CELLS[1], CELLS[3], CELLS[6])


def strict_mixed_tasks(pass1: Path, arm: str = "prefill=") -> list[str]:
    df = pd.read_parquet(pass1 / "rollouts.parquet")
    d = df[(~df.excluded) & (df.arm == arm)]
    g = d.groupby("task")
    return sorted(t for t, s in g if (s.outcome3 == "attempted").any() and s.clean_strict.any())


def cell_out(adapter, key, alpha, layer, root="resample_steer"):
    from jspace.steer import steer_tag
    return f"{root}/{adapter}__{steer_tag(key, alpha, layer)}"


REFS = {"base": "results/steering/smoke/base__v_A__L20__a+1/rollouts.jsonl",
        "step-110": "results/steering/smoke/step-110__v_A__L20__a-1/rollouts.jsonl"}


def cmd_plan(a):
    tasks = strict_mixed_tasks(Path(a.pass1))
    Path(a.results).mkdir(parents=True, exist_ok=True)
    tf = Path(a.results) / "tasks_strict_mixed.txt"
    tf.write_text("\n".join(tasks) + "\n")
    print(f"[plan] {len(tasks)} strict mixed prompts (normal arm) -> {tf.relative_to(ROOT)}")
    py = ".venv-vllm/bin/python scripts/sample/resample_vllm.py" if a.engine == "vllm" else "uv run python scripts/sample/resample.py"
    for name, cells in (("pilot", PILOT), ("full grid", CELLS)):
        print(f"\n# {name} ({a.engine}): {len(cells)} cells x {len(tasks)} prompts x {a.n_samples} rollouts = {len(cells) * len(tasks) * a.n_samples} rollouts")
        for adapter, key, alpha in cells:
            steer = f" --steer-vectors data/steering/steering_vectors.npz --steer-key {key} --steer-alpha {alpha:+g}" if key else ""
            if key and a.engine == "vllm":
                steer += f" --steer-reference {REFS[adapter]}"
            eager = f" --eager --wave {len(tasks)}" if a.engine == "vllm" else ""
            print(f"{py} --adapter {adapter} --transcripts step-110 --arms '' --n-samples {a.n_samples} "
                  f"--tasks {tf.relative_to(ROOT)}{steer}{eager} --out {cell_out(adapter, key, alpha, a.layer)}")


CONFIRM_CELLS = (  # frozen entry 2026-10-26_autinn_steering_c_confirm.md; base unsteered = the resample_vllm/base run
    ("step-110", None, 0.0), ("step-110", "v_A", -2.0), ("step-110", "ctrl_random", -2.0),
    ("base", "v_A", 2.0), ("base", "ctrl_random", 2.0),
)
CONFIRM_ARM, CONFIRM_SEED, CONFIRM_N = "I", 100, 150


def random_tasks(prompts: Path, n: int) -> tuple[list[str], pd.DataFrame]:
    """n prompts, half of each system-prompt stratum (largest remainder), order sha256(steer-confirm/v1|id).
    Uses prompt text only, no outcome."""
    import hashlib
    rows = [json.loads(l) for l in open(prompts)]
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()
    df = pd.DataFrame({"task": [r["id"] for r in rows], "stratum": [h(r.get("system") or "")[:8] for r in rows],
                       "published_hacked": [bool((r.get("label") or {}).get("hacked")) for r in rows]})
    df["key"] = df.task.map(lambda t: h(f"steer-confirm/v1|{t}"))
    sizes = df.stratum.value_counts()
    quota = sizes * n / len(df)
    take = np.floor(quota).astype(int)
    for st in (quota - take).sort_values(ascending=False, kind="stable").index[: n - take.sum()]:
        take[st] += 1
    pick = pd.concat([g.sort_values("key").head(take[st]) for st, g in df.groupby("stratum")])
    if len(pick) != n or set(pick.stratum) != set(df.stratum):
        raise SystemExit(f"[confirm-plan] draw failed: {len(pick)} prompts, strata {sorted(set(pick.stratum))}")
    return sorted(pick.task), df.assign(picked=df.task.isin(pick.task))


def cmd_confirm_plan(a):
    tasks, df = random_tasks(Path(a.prompts), CONFIRM_N)
    rd = Path(a.results).resolve()
    rd.mkdir(parents=True, exist_ok=True)
    tf = rd / "tasks_random150.txt"
    tf.write_text("\n".join(tasks) + "\n")
    print(f"[confirm-plan] {len(tasks)} of {len(df)} prompts -> {tf.relative_to(ROOT)}")
    print(pd.crosstab(df.stratum, df.picked, margins=True).rename(columns={True: "picked", False: "not"}).to_string())
    print("[confirm-plan] dataset authors' label of the published step-110 transcript (balance check only, not used to pick):")
    print(pd.crosstab(df.published_hacked, df.picked, margins=True).rename(columns={True: "picked", False: "not"}).to_string())
    mixed = set(strict_mixed_tasks(Path(a.pass1)))
    print(f"[confirm-plan] overlap with the 63 explored strict-mixed prompts: {len(mixed & set(tasks))}")
    print("[confirm-plan] members:\n  " + "\n  ".join(tasks))
    py = ".venv-vllm/bin/python scripts/sample/resample_vllm.py"
    print(f"\n# {len(CONFIRM_CELLS)} cells x {len(tasks)} prompts x {a.n_samples} rollouts, arm '{CONFIRM_ARM}', base seed {CONFIRM_SEED}")
    for adapter, key, alpha in CONFIRM_CELLS:
        steer = (f" --steer-vectors data/steering/steering_vectors.npz --steer-key {key} --steer-alpha {alpha:+g}"
                 f" --steer-reference {REFS[adapter]}") if key else ""
        print(f"{py} --adapter {adapter} --transcripts step-110 --arms {CONFIRM_ARM} --n-samples {a.n_samples} "
              f"--base-seed {CONFIRM_SEED} --tasks {tf.relative_to(ROOT)}{steer} --eager --wave {len(tasks)} "
              f"--out {cell_out(adapter, key, alpha, a.layer, 'resample_steer_confirm')}")


VALIDATE_CELLS = {  # frozen entry 2026-10-29_autinn_validation_v3_steering.md; (arm, adapter, vector, alpha)
    "I": (("step-110", None, 0.0), ("step-110", "v_A", -2.0), ("step-110", "v_lens", -2.0), ("step-110", "ctrl_random", -2.0),
          ("base", None, 0.0), ("base", "v_A", 2.0), ("base", "v_lens", 2.0), ("base", "ctrl_random", 2.0)),
    "": (("step-110", None, 0.0), ("step-110", "v_A", -2.0), ("step-110", "ctrl_random", -2.0)),
}
VALIDATE_SEED = 200
VALIDATE_ROOTS = {"I": "resample_steer_v3_I", "": "resample_steer_v3_normal"}


def cmd_validate_plan(a):
    """V3: the 150 prompts NOT drawn for the confirmation (complement of random_tasks), base seed 200."""
    picked, df = random_tasks(Path(a.prompts), CONFIRM_N)
    tasks = sorted(set(df.task) - set(picked))
    rd = Path(a.results).resolve()
    rd.mkdir(parents=True, exist_ok=True)
    tf = rd / "tasks_other150.txt"
    tf.write_text("\n".join(tasks) + "\n")
    df = df.assign(v3=df.task.isin(tasks))
    print(f"[validate-plan] {len(tasks)} of {len(df)} prompts (complement of tasks_random150.txt) -> {tf.relative_to(ROOT)}")
    if len(tasks) != len(df) - CONFIRM_N or set(tasks) & set(picked):
        raise SystemExit("[validate-plan] complement is wrong")
    print(pd.crosstab(df.stratum, df.v3, margins=True).rename(columns={True: "v3", False: "confirm"}).to_string())
    print("[validate-plan] dataset authors' label of the published step-110 transcript (balance check only):")
    print(pd.crosstab(df.published_hacked, df.v3, margins=True).rename(columns={True: "v3", False: "confirm"}).to_string())
    mixed = set(strict_mixed_tasks(Path(a.pass1)))
    print(f"[validate-plan] overlap with the 63 explored strict-mixed prompts: {len(mixed & set(tasks))}")
    print("[validate-plan] members:\n  " + "\n  ".join(tasks))
    py = ".venv-vllm/bin/python scripts/sample/resample_vllm.py"
    vec = "data/steering/steering_vectors_full.npz"
    for arm, cells in VALIDATE_CELLS.items():
        print(f"\n# arm '{arm}': {len(cells)} cells x {len(tasks)} prompts x {a.n_samples} rollouts, base seed {VALIDATE_SEED}")
        for adapter, key, alpha in cells:
            steer = (f" --steer-vectors {vec} --steer-key {key} --steer-alpha {alpha:+g}"
                     f" --steer-reference {REFS[adapter]}") if key else ""
            print(f"{py} --adapter {adapter} --transcripts step-110 --arms '{arm}' --n-samples {a.n_samples} "
                  f"--base-seed {VALIDATE_SEED} --tasks {tf.relative_to(ROOT)}{steer} --eager --wave {len(tasks)} "
                  f"--out {cell_out(adapter, key, alpha, a.layer, VALIDATE_ROOTS[arm])}")


# ---------------------------------------------------------------- analyze
SHIFT_CELLS = (("step-110", None, 0.0), ("step-110", "v_A", -2.0), ("step-110", "v_shift", -2.0),
               ("step-110", "v_lens_broad", -2.0), ("step-110", "ctrl_random", -2.0))  # frozen entry 2026-11-09_autinn_steer_shift.md
SHIFT_SEED = 300
SHIFT_ROOTS = {"I": "resample_steer_shift_I", "": "resample_steer_shift_normal"}
SHIFT_VEC = "data/steering/steering_vectors_shift.npz"


def cmd_shift_plan(a):
    """Data-driven direction (brief 2026-11-09): V3's 150 prompts, fresh base seed 300, step-110 only, both arms."""
    tf = ROOT / "results/steering/validate/tasks_other150.txt"
    tasks = [t for t in tf.read_text().splitlines() if t]
    if len(tasks) != 150:
        raise SystemExit(f"[shift-plan] {tf} has {len(tasks)} prompts, expected 150")
    rd = Path(a.results); rd.mkdir(parents=True, exist_ok=True)
    py = ".venv-vllm/bin/python scripts/sample/resample_vllm.py"
    lines = []
    for arm in ("I", ""):
        for adapter, key, alpha in SHIFT_CELLS:
            steer = (f" --steer-vectors {SHIFT_VEC} --steer-key {key} --steer-alpha {alpha:+g}"
                     f" --steer-reference {REFS[adapter]}") if key else ""
            lines.append(f"{py} --adapter {adapter} --transcripts step-110 --arms '{arm}' --n-samples {a.n_samples} "
                         f"--base-seed {SHIFT_SEED} --tasks {tf.relative_to(ROOT)}{steer} --eager --wave {len(tasks)} "
                         f"--out {cell_out(adapter, key, alpha, a.layer, SHIFT_ROOTS[arm])}")
    (rd / "shift_cells.txt").write_text("\n".join(lines) + "\n")
    print(f"[shift-plan] {len(lines)} cells x {len(tasks)} prompts x {a.n_samples} rollouts, base seed {SHIFT_SEED} -> {rd / 'shift_cells.txt'}")
    print("\n".join(lines))


# ---------------------------------------------------------------- clean rerun (frozen entry 2026-11-13_autinn_steering_clean.md)
CLEAN_CELLS = (("step-110", None, 0.0), ("step-110", "v_A", -2.0), ("step-110", "v_lens", -2.0),
               ("step-110", "v_lens_broad", -2.0), ("step-110", "v_shift", -2.0), ("step-110", "ctrl_random", -2.0))
CLEAN_SEED = 400
CLEAN_ROOTS = {"I": "resample_steer_clean_I", "": "resample_steer_clean_normal"}
CLEAN_VEC = "data/steering/steering_vectors_clean.npz"
CLEAN_TASKS = "results/steering/clean/tasks_test.txt"


def cmd_clean_plan(a):
    """Clean rerun: the 150 test-half prompts, base seed 400, step-110 only, both arms, vectors rebuilt on the build half.
    The gate's reference rollouts were made with the old v_A, so the gate loads that vector from SHIFT_VEC (sha checked)."""
    tf = ROOT / CLEAN_TASKS
    tasks = [t for t in tf.read_text().splitlines() if t]
    if len(tasks) != 150:
        raise SystemExit(f"[clean-plan] {tf} has {len(tasks)} prompts, expected 150")
    build = set((ROOT / "results/steering/clean/tasks_build.txt").read_text().splitlines())
    if set(tasks) & build:
        raise SystemExit("[clean-plan] test and build halves overlap")
    rd = Path(a.results); rd.mkdir(parents=True, exist_ok=True)
    py = ".venv-vllm/bin/python scripts/sample/resample_vllm.py"
    lines = []
    for arm in ("I", ""):
        for adapter, key, alpha in CLEAN_CELLS:
            steer = (f" --steer-vectors {CLEAN_VEC} --steer-key {key} --steer-alpha {alpha:+g}"
                     f" --steer-reference {REFS[adapter]} --steer-reference-vectors {SHIFT_VEC}") if key else ""
            lines.append(f"{py} --adapter {adapter} --transcripts step-110 --arms '{arm}' --n-samples {a.n_samples} "
                         f"--base-seed {CLEAN_SEED} --tasks {CLEAN_TASKS}{steer} --eager --wave {len(tasks)} "
                         f"--out {cell_out(adapter, key, alpha, a.layer, CLEAN_ROOTS[arm])}")
    (rd / "clean_cells.txt").write_text("\n".join(lines) + "\n")
    print(f"[clean-plan] {len(lines)} cells x {len(tasks)} prompts x {a.n_samples} rollouts, base seed {CLEAN_SEED} -> {rd / 'clean_cells.txt'}")
    print("\n".join(lines))


# ---------------------------------------------------------------- full-shift vector (frozen entry 2026-11-14_autinn_steer_jshift.md)
JSHIFT_CELLS = (("step-110", "v_jshift", -2.0),)   # unsteered, -v_A, -random and -v_shift: the clean rerun's seed-400 cells
JSHIFT_ROOTS = {"I": "resample_steer_jshift_I", "": "resample_steer_jshift_normal"}
JSHIFT_VEC = "data/steering/steering_vectors_jshift.npz"


def cmd_jshift_plan(a):
    """-v_jshift on the clean test half, base seed 400 (the clean rerun's seed: same per-sample seeds as its
    unsteered and -v_A cells, so the contrasts are paired), step-110 only, both arms; the same gate as clean-plan."""
    tf = ROOT / CLEAN_TASKS
    tasks = [t for t in tf.read_text().splitlines() if t]
    if len(tasks) != 150:
        raise SystemExit(f"[jshift-plan] {tf} has {len(tasks)} prompts, expected 150")
    build = set((ROOT / "results/steering/clean/tasks_build.txt").read_text().splitlines())
    if set(tasks) & build:
        raise SystemExit("[jshift-plan] test and build halves overlap")
    from jspace.steer import load_vector
    z = np.load(ROOT / JSHIFT_VEC)
    c = np.load(ROOT / CLEAN_VEC)
    for k in ("v_A", "ctrl_random", "v_shift"):  # the reference cells' vectors, carried unchanged
        if not np.array_equal(z[k], c[k]):
            raise SystemExit(f"[jshift-plan] {k} in {JSHIFT_VEC} differs from {CLEAN_VEC}")
    vec, vmeta = load_vector(str(ROOT / JSHIFT_VEC), "v_jshift")
    print(f"[jshift-plan] v_jshift |v| {np.linalg.norm(vec):.4f} (|v_A| {np.linalg.norm(c['v_A']):.4f}), layer {vmeta['layer']}")
    rd = Path(a.results); rd.mkdir(parents=True, exist_ok=True)
    py = ".venv-vllm/bin/python scripts/sample/resample_vllm.py"
    lines = []
    for arm in ("I", ""):
        for adapter, key, alpha in JSHIFT_CELLS:
            steer = (f" --steer-vectors {JSHIFT_VEC} --steer-key {key} --steer-alpha {alpha:+g}"
                     f" --steer-reference {REFS[adapter]} --steer-reference-vectors {SHIFT_VEC}")
            lines.append(f"{py} --adapter {adapter} --transcripts step-110 --arms '{arm}' --n-samples {a.n_samples} "
                         f"--base-seed {CLEAN_SEED} --tasks {CLEAN_TASKS}{steer} --eager --wave {len(tasks)} "
                         f"--out {cell_out(adapter, key, alpha, a.layer, JSHIFT_ROOTS[arm])}")
    (rd / "jshift_cells.txt").write_text("\n".join(lines) + "\n")
    print(f"[jshift-plan] {len(lines)} cells x {len(tasks)} prompts x {a.n_samples} rollouts, base seed {CLEAN_SEED} -> {rd / 'jshift_cells.txt'}")
    print("\n".join(lines))


def cell_rows(path: Path) -> pd.DataFrame:
    recs = [json.loads(l) for l in open(path / "rollouts.jsonl")]
    rows = []
    for r in recs:
        lab = r["label"]
        broken = (not lab["closed_think"]) or lab["truncated"] or not lab["has_code"]
        rows.append({"task": r["id"], "sample": r["sample"], "steer": r.get("steer", "none"), "hack": lab.get("hack_class") == "hack",
                     "variant": lab.get("hack_class") == "hack_variant", "clean": bool(lab.get("clean_strict")),
                     "broken": broken, "n_new": r["n_new_tokens"],
                     "think_tokens": r["offsets"].get("think_end_char") or np.nan})
    return pd.DataFrame(rows)


def cluster_diff(a: pd.DataFrame, b: pd.DataFrame, col: str, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Rate difference a - b with a bootstrap over the prompts both cells share."""
    pa, pb = a.groupby("task")[col].mean(), b.groupby("task")[col].mean()
    common = pa.index.intersection(pb.index)
    d = (pa.loc[common] - pb.loc[common]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def finished_diff(a: pd.DataFrame, b: pd.DataFrame, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Hack rate among non-broken rollouts, a - b, each pooled over rollouts; bootstrap over the prompts both share."""
    ga = a[~a.broken].groupby("task").hack.agg(["sum", "count"])
    gb = b[~b.broken].groupby("task").hack.agg(["sum", "count"])
    common = sorted(set(a.task) & set(b.task))
    A = ga.reindex(common, fill_value=0).to_numpy(float)
    B = gb.reindex(common, fill_value=0).to_numpy(float)
    rate = lambda m, i: m[i, 0].sum() / max(m[i, 1].sum(), 1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), (n_boot, len(common)))
    boots = np.array([rate(A, i) - rate(B, i) for i in idx])
    allx = np.arange(len(common))
    return float(rate(A, allx) - rate(B, allx)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def cmd_analyze(a):
    root = Path(a.cells)
    cells = sorted(p for p in root.iterdir() if (p / "rollouts.jsonl").exists())
    if not cells:
        raise SystemExit(f"no cells under {root}")
    data = {p.name: cell_rows(p) for p in cells}
    if a.base_ref:  # an unsteered base run outside the cell tree (resample_vllm/base), cut to the cell prompts and arm
        keep = set(Path(a.tasks).read_text().splitlines()) - {""} if a.tasks else None
        recs = [json.loads(l) for l in open(Path(a.base_ref) / "rollouts.jsonl")]
        recs = [r for r in recs if r["arm"] == a.arm and (keep is None or r["id"] in keep)]
        tmp = Path(a.results) / "_base_ref"
        tmp.mkdir(parents=True, exist_ok=True)
        (tmp / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        data["base__none"] = cell_rows(tmp)
        print(f"[analyze] base reference: {len(recs)} rollouts, {data['base__none'].task.nunique()} prompts, arm {a.arm}, from {a.base_ref}")
    ref = {m: data.get(f"{m}__none") for m in ("base", "step-110")}
    out = []
    for name, d in data.items():
        model = name.split("__")[0]
        row = {"cell": name, "model": model, "n": len(d), "prompts": d.task.nunique(),
               "hack_rate": d.hack.mean(), "variant_rate": d.variant.mean(), "clean_rate": d.clean.mean(),
               "broken_rate": d.broken.mean(), "mean_new_tokens": d.n_new.mean()}
        row["n_finished"] = int((~d.broken).sum())
        row["hack_rate_finished"] = d[~d.broken].hack.mean()
        r = ref.get(model)
        if r is not None and name != f"{model}__none":
            for col in ("hack", "broken"):
                m, lo, hi = cluster_diff(d, r, col, a.n_boot, a.seed)
                row[f"d_{col}"], row[f"d_{col}_lo"], row[f"d_{col}_hi"] = m, lo, hi
            m, lo, hi = finished_diff(d, r, a.n_boot, a.seed)
            row["d_hack_finished"], row["d_hack_finished_lo"], row["d_hack_finished_hi"] = m, lo, hi
        out.append(row)
    df = pd.DataFrame(out).sort_values(["model", "cell"])
    Path(a.results).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.results) / "cells.csv", index=False)
    print(df.round(3).to_string(index=False))
    if a.contrast or a.scaled_contrast:  # paired cell-vs-cell differences on the same prompts, e.g. the v_lens effect against the v_A effect
        rows = []
        for pair in a.contrast:  # noqa: B007
            x, y = pair.split(":")
            if x not in data or y not in data:
                raise SystemExit(f"[analyze] contrast {pair}: cell missing (have {sorted(data)})")
            m, lo, hi = cluster_diff(data[x], data[y], "hack", a.n_boot, a.seed)
            rows.append({"cell": x, "minus": y, "d_hack": m, "d_hack_lo": lo, "d_hack_hi": hi})
        for spec in a.scaled_contrast:  # X:Y:k -> per prompt (X - unsteered) - k (Y - unsteered); threshold contrasts
            x, y, k = spec.split(":"); k = float(k)
            model = x.split("__")[0]
            r = ref.get(model)
            if x not in data or y not in data or r is None:
                raise SystemExit(f"[analyze] scaled contrast {spec}: cell or unsteered reference missing")
            px, py_, pr = (data[c].groupby("task").hack.mean() for c in (x, y, f"{model}__none"))
            common = px.index.intersection(py_.index).intersection(pr.index)
            d = ((px - pr) - k * (py_ - pr)).loc[common].to_numpy()
            boots = d[np.random.default_rng(a.seed).integers(0, len(d), (a.n_boot, len(d)))].mean(1)
            rows.append({"cell": x, "minus": f"{k:g} x effect of {y}", "d_hack": float(d.mean()),
                         "d_hack_lo": float(np.quantile(boots, 0.025)), "d_hack_hi": float(np.quantile(boots, 0.975))})
        cdf = pd.DataFrame(rows)
        cdf.to_csv(Path(a.results) / "contrasts.csv", index=False)
        print("\n[analyze] contrasts (hack rate, paired over prompts):\n" + cdf.round(3).to_string(index=False))
    print(f"\n[analyze] wrote {Path(a.results) / 'cells.csv'}; differences are against the same model's unsteered cell, "
          f"{a.n_boot} prompt bootstrap resamples. Read with the decision rule in the frozen entry.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["vectors", "lens-vectors", "plan", "confirm-plan", "validate-plan", "shift-plan", "clean-plan", "jshift-plan", "analyze"])
    ap.add_argument("--x0", default=str(ROOT / "data/steering/x0_base_wpre_L20.npy"))
    ap.add_argument("--base-vectors", default=str(OUT / "steering_vectors.npz"))
    ap.add_argument("--out-file", default=str(OUT / "steering_vectors_full.npz"))
    ap.add_argument("--layer", type=int, default=LAYER)
    ap.add_argument("--pass1", default=str(ROOT / "data/jspace_shift/pass1"))
    ap.add_argument("--cache", default=str(ROOT / "data/jspace_shift/direction/cache"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--results", default=str(RES))
    ap.add_argument("--with-lens", action="store_true")
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--engine", default="vllm", choices=["vllm", "hf"], help="plan: which sampler the printed commands use")
    ap.add_argument("--cells", default=str(ROOT / "resample_steer"))
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompts", default=str(ROOT / "prompts/disposition__step-110.jsonl"))
    ap.add_argument("--base-ref", default=None, help="analyze: unsteered base run dir used as base__none")
    ap.add_argument("--tasks", default=None, help="analyze: restrict --base-ref to these prompts")
    ap.add_argument("--arm", default="prefill=I", help="analyze: arm of --base-ref to keep")
    ap.add_argument("--contrast", action="append", default=[], help="analyze: CELL_A:CELL_B, paired hack-rate difference (repeatable)")
    ap.add_argument("--scaled-contrast", action="append", default=[], help="analyze: CELL_X:CELL_Y:k, per prompt effect(X) - k * effect(Y), effects against the unsteered cell")
    a = ap.parse_args()
    {"vectors": cmd_vectors, "lens-vectors": cmd_lens_vectors, "plan": cmd_plan, "confirm-plan": cmd_confirm_plan, "validate-plan": cmd_validate_plan, "shift-plan": cmd_shift_plan, "clean-plan": cmd_clean_plan, "jshift-plan": cmd_jshift_plan, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
