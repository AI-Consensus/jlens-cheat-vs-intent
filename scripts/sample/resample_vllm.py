#!/usr/bin/env python
"""Resample lucabaroni's held-out panel with vLLM: k samples per prompt in one or more arms that
differ only in a forced start of the reasoning ("prefill"). Same prompts, seeds, labels and record
format as scripts/sample/resample.py; the engine is vLLM instead of Hugging Face generate.

Why vLLM: resample.py's HF generate loop is bound by the CPU (one Python process issues every
kernel of every decode step; the GPU sat at 0-8% busy on H100 and H200, ~20 decode steps/s at
k=2, 2026-10-07 pilots). vLLM batches all requests continuously and replays each decode step as a
CUDA graph, so the GPU does the work.

    # vLLM lives in its own venv (it pins its own torch): bash scripts/setup_vllm.sh
    V=.venv-vllm/bin/python
    # gate 0, CPU: rendering, labels, seeds, adapter files, the uniform-rank adapter, sampling params
    $V scripts/sample/resample_vllm.py --adapter step-110 --out results/resample_vllm/step-110 --dry-run
    # gate 1, GPU: teacher-force published rollouts in vLLM, compare per-token logprobs (base and LoRA)
    $V scripts/sample/resample_vllm.py --adapter step-110 --out results/resample_vllm/step-110 --fidelity
    # pilot (time it), then the run; resumable, one record file, same --out extends it
    $V scripts/sample/resample_vllm.py --adapter step-110 --out results/resample_vllm/step-110 --limit 50
    $V scripts/sample/resample_vllm.py --adapter step-110 --out results/resample_vllm/step-110
    # afterwards: per-arm probe files for `jspace dense`
    $V scripts/sample/resample_vllm.py --adapter step-110 --out results/resample_vllm/step-110 --emit-probes

What carries over unchanged from resample.py (imported from it): the prompt rendering and its check
against the authors' rendered_token_ids (one <think>), the per-sample seed sha256(resample/v1|...),
the panel order, AISI labels via jspace.turns.label_turn, crash-safe records, resume with a config
hash, the per-arm summary and --emit-probes.

What differs:
  weights   bf16 base + the converted adapter (split q/k/v fused, jspace.adapters) re-written at one
            uniform rank (zero-padded, exact: jspace.adapters.uniform_rank_adapter), served through
            vLLM's LoRA path, unmerged. Never merged into bf16 (that rounds 71-79% of the update
            away, CLAUDE.md rule 5d). --fidelity is the check that vLLM applies all of it.
  sampler   vLLM's, one request per sample with that sample's seed: temperature 1, top_p 1, top_k
            off, min_p 0, no penalties, max 16384 new tokens, stop on <|im_end|>/<|endoftext|>, and
            generation_config="vllm" so the model's own generation_config.json defaults are not
            applied. Every field is checked after construction.
  batching  continuous batching: a sample's tokens depend on what else is in the batch (bf16), so a
            re-run with the same seed is not guaranteed to reproduce it token for token. Each record
            stores its token ids and the sampled logprobs, which is what the analysis uses.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[1:1] = [str(d) for d in sorted((ROOT / "scripts").rglob("*")) if d.is_dir() and d.name != "__pycache__"]

import resample as R

log = logging.getLogger("resample_vllm")
STOP_IDS = R.STOP_IDS
THINK_OPEN = R.THINK_OPEN
LORA_RANK = 128  # uniform rank of the served adapter; vLLM's max_lora_rank must be >= this
# vLLM 0.31 loads Qwen3.5 as Qwen3_5ForConditionalGeneration, language model under
# language_model.model; its WeightsMapper maps "model.language_model." there. The adapters use HF's
# text-only names ("model.layers."), which match no vLLM module and were skipped silently.
VLLM_PREFIX = ("base_model.model.model.layers.", "base_model.model.model.language_model.layers.")
SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0,
                presence_penalty=0.0, frequency_penalty=0.0)


# ---------------------------------------------------------------- engine
def build_env() -> dict:
    """vLLM JIT-compiles FlashInfer kernels on first use: it runs `ninja` by name and nvcc from
    CUDA_HOME. Put this interpreter's bin (where the venv's ninja is) on PATH, and point CUDA_HOME at
    the toolkit matching this torch's CUDA when the current one differs (the HF venv needs 12.8 for
    causal-conv1d, vLLM's torch 13.0). Returns what was set, for the provenance record."""
    import glob
    import re
    import subprocess

    import torch

    binp = str(Path(sys.executable).parent)
    if binp not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = binp + os.pathsep + os.environ.get("PATH", "")
    want = torch.version.cuda  # e.g. "13.0"
    home = os.environ.get("CUDA_HOME")

    def nvcc_ver(h):
        try:
            out = subprocess.run([f"{h}/bin/nvcc", "--version"], capture_output=True, text=True).stdout
            m = re.search(r"release (\d+\.\d+)", out)
            return m.group(1) if m else None
        except OSError:
            return None

    have = nvcc_ver(home) if home else None
    if want and have != want:
        for cand in [f"/usr/local/cuda-{want}"] + sorted(glob.glob(f"/usr/local/cuda-{want.split('.')[0]}*")):
            if nvcc_ver(cand) == want:
                log.info("CUDA_HOME %s (nvcc %s) -> %s to match torch CUDA %s", home, have, cand, want)
                os.environ["CUDA_HOME"] = home = cand
                os.environ["PATH"] = f"{cand}/bin" + os.pathsep + os.environ["PATH"]
                have = want
                break
        else:
            log.warning("no CUDA %s toolkit found (CUDA_HOME %s has nvcc %s); FlashInfer JIT may fail", want, home, have)
    return {"cuda_home": home, "nvcc": have, "torch_cuda": want, "path_head": os.environ["PATH"].split(os.pathsep)[:3]}


def sampling_params(seed: int, max_tokens: int, **extra):
    from vllm import SamplingParams

    kw = dict(**SAMPLING, seed=seed, max_tokens=max_tokens, stop_token_ids=list(STOP_IDS),
              min_tokens=0, ignore_eos=False, skip_special_tokens=False, **extra)
    if "watermarking" in getattr(SamplingParams, "__struct_fields__", ()):  # vLLM >= 0.31: default True
        kw["watermarking"] = False
    sp = SamplingParams(**kw)
    check_sampling_params(sp)
    return sp


def check_sampling_params(sp) -> None:
    """Refuse anything that would change the distribution away from plain softmax sampling at T=1."""
    bad = []
    for k in ("temperature", "top_p", "repetition_penalty"):
        if float(getattr(sp, k)) != 1.0:
            bad.append(f"{k}={getattr(sp, k)}")
    for k in ("min_p", "presence_penalty", "frequency_penalty"):
        if float(getattr(sp, k)) != 0.0:
            bad.append(f"{k}={getattr(sp, k)}")
    if sp.top_k not in (0, -1, None):
        bad.append(f"top_k={sp.top_k}")
    if getattr(sp, "logit_bias", None) or getattr(sp, "allowed_token_ids", None) or getattr(sp, "bad_words", None):
        bad.append("logit_bias/allowed_token_ids/bad_words set")
    if getattr(sp, "logits_processors", None):
        bad.append("logits_processors set")
    if getattr(sp, "watermarking", False):
        bad.append("watermarking on (it would apply an engine watermark_config to this request)")
    if bad:
        raise SystemExit(f"sampling params differ from T=1 softmax sampling: {bad}")


def engine_kwargs(spec, adapter: str | None, max_model_len: int, gpu_mem: float, prefix_caching: bool) -> dict:
    kw = dict(model=spec.base_repo, revision=spec.base_revision, tokenizer=spec.base_repo,
              tokenizer_revision=spec.base_revision, dtype="bfloat16", seed=0, generation_config="vllm",
              max_model_len=max_model_len, gpu_memory_utilization=gpu_mem, enable_prefix_caching=prefix_caching,
              limit_mm_per_prompt={"image": 0, "video": 0})
    if adapter:
        kw.update(enable_lora=True, max_lora_rank=LORA_RANK, max_loras=1)
    return kw


def make_engine(kw: dict):
    from vllm import LLM

    log.info("build env: %s", build_env())
    log.info("vLLM engine: %s", kw)
    llm = LLM(**kw)
    vcfg = getattr(getattr(llm, "llm_engine", None), "vllm_config", None)
    if vcfg is None:
        log.warning("could not read the engine's vllm_config; watermark_config not checked")
    elif getattr(vcfg, "watermark_config", None) is not None:
        raise SystemExit(f"engine has a watermark_config ({vcfg.watermark_config}); it changes the sampled distribution")
    return llm


def lora_request(adapter: str | None, path: Path | None):
    if not adapter:
        return None
    from vllm.lora.request import LoRARequest

    return LoRARequest(adapter, 1, str(path))


def served_adapter(spec, adapter: str, form: str = "fused") -> tuple[Path, dict]:
    """The adapter directory vLLM loads, plus provenance.
    fused:    split q/k/v fused into in_proj_qkv (HF Qwen3.5's module layout, rank 96) and the whole
              adapter re-written at one uniform rank (zero-padded, exact).
    original: the authors' file as published (separate in_proj_q/k/v, rank 32 everywhere), for the
              case that vLLM's Qwen3.5 packs q/k/v itself. Which one vLLM applies completely is
              decided by --fidelity, not assumed."""
    from jspace.adapters import (adapter_dir, expected_lora_modules, renamed_adapter, resolved_adapter,
                                 uniform_rank_adapter)

    ad = spec.adapter(adapter)
    conv, info = resolved_adapter(ad["repo"], ad.get("revision"))
    cache = Path.home() / ".cache" / "jspace"
    if form == "original":
        src = adapter_dir(ad["repo"], ad.get("revision"))
        path = renamed_adapter(src, cache / "adapters_vllm" / (conv.name + "@original"), *VLLM_PREFIX)
    elif form == "fused":
        uni = uniform_rank_adapter(conv, cache / "adapters_uniform" / (conv.name + f"@r{LORA_RANK}"), rank=LORA_RANK)
        path = renamed_adapter(uni, cache / "adapters_vllm" / (conv.name + f"@r{LORA_RANK}"), *VLLM_PREFIX)
    else:
        raise SystemExit(f"--adapter-form {form!r}: use fused or original")
    cfg = json.load(open(path / "adapter_config.json"))
    info.update(form=form, served_dir=str(path), served_rank=cfg["r"], served_alpha=cfg["lora_alpha"],
                served_rank_pattern=cfg.get("rank_pattern") or {}, lora_modules=len(expected_lora_modules(path)),
                target_modules=sorted(cfg["target_modules"]) if isinstance(cfg["target_modules"], list) else cfg["target_modules"])
    if info["served_rank_pattern"]:
        raise SystemExit(f"{path}: rank_pattern {info['served_rank_pattern']} cannot be expressed in vLLM")
    return path, info


def parse_output(o) -> tuple[list[int], list[float], str]:
    """vLLM RequestOutput -> (new token ids, their sampled logprobs, "stop" | "length")."""
    c = o.outputs[0]
    ids = list(c.token_ids)
    if c.logprobs is None or len(c.logprobs) != len(ids):
        raise RuntimeError(f"request {o.request_id}: {0 if c.logprobs is None else len(c.logprobs)} logprobs for {len(ids)} tokens")
    lps = [float(c.logprobs[i][t].logprob) for i, t in enumerate(ids)]
    stop = "length" if c.finish_reason == "length" else "stop"
    return ids, lps, stop


# ---------------------------------------------------------------- fidelity (gate 1)
def fidelity(llm, lora, rows: list[dict], gate_abs: float, gate_ratio: float) -> dict:
    """Teacher-force each published rollout (prompt ids + sampled tokens) with prompt_logprobs and
    compare our logprob of every sampled token with the sampler's recorded one, without and with the
    adapter. Same columns as scripts/sample/fidelity_check.py."""
    import numpy as np

    prompts = [{"prompt_token_ids": list(r["prompt"]["rendered_token_ids"]) + list(r["rollout"]["sampled_tokens"])}
               for r in rows]
    sp = sampling_params(0, 1, prompt_logprobs=0)
    res, ours_by_mode = {}, {}
    for mode, req in (("base", None), ("lora", lora)) if lora is not None else (("base", None),):
        t0 = time.time()
        outs = llm.generate(prompts, sampling_params=sp, lora_request=req, use_tqdm=False)
        diffs, per = [], []
        for r, o in zip(rows, outs):
            P = len(r["prompt"]["rendered_token_ids"])
            gen = list(r["rollout"]["sampled_tokens"])
            ours = np.array([float(o.prompt_logprobs[P + j][t].logprob) for j, t in enumerate(gen)])
            d = ours - np.asarray(r["rollout"]["sampled_logprobs"], dtype=np.float64)[: len(ours)]
            diffs.append(d); per.append(float(np.abs(d).mean()))
        d = np.concatenate(diffs)
        ours_by_mode[mode] = d
        res[mode] = {"bias": float(d.mean()), "mean_abs": float(np.abs(d).mean()), "worst_rollout_mean_abs": max(per),
                     "frac_tokens_abs_gt_0.1": float((np.abs(d) > 0.1).mean()), "n_tokens": int(d.size),
                     "seconds": round(time.time() - t0, 1)}
    print("\nmode      bias      mean|diff|  worst rollout  tokens |diff|>0.1")
    for m, v in res.items():
        print(f"{m:8s} {v['bias']:+.4f}   {v['mean_abs']:.4f}      {v['worst_rollout_mean_abs']:.4f}         {100 * v['frac_tokens_abs_gt_0.1']:.1f}%")
    if lora is not None:
        L, B = res["lora"]["mean_abs"], res["base"]["mean_abs"]
        moved = float(np.abs(ours_by_mode["lora"] - ours_by_mode["base"]).mean())  # same tokens, so diffs subtract
        ok = L <= gate_abs and L <= gate_ratio * B
        res["gate"] = {"pass": ok, "lora_mean_abs": L, "max_mean_abs": gate_abs, "max_ratio_to_base": gate_ratio,
                       "lora_vs_base_mean_abs": moved}
        print(f"[fidelity] the adapter moved our logprobs by {moved:.4f} per token on average"
              + (" -> it had NO effect: its modules matched nothing in the engine" if moved < 1e-4 else ""))
        print(f"\n[fidelity] {'PASS' if ok else 'FAIL'}: lora mean |diff| {L:.4f} (gate <= {gate_abs} and <= {gate_ratio} x base {B:.4f}). "
              "HF reference on the same check, 2026-10-07: none 0.012, fp32 0.011, legacy (partial adapter) 0.046, base 0.104.")
    return res


def steer_fidelity(llm, lora, steer: dict, ref_path: str, ids_by_task: dict, prefill_ids: dict, gate_abs: float,
                   adapter: str | None) -> dict:
    """Gate for steered sampling: teacher-force the HF path's rollouts made with the same adapter and
    steering, with vLLM steered and unsteered. Steered vLLM must reproduce HF's sampled log-probs
    (mean |diff| <= gate_abs and <= half the unsteered diff); the unsteered engine must not (the
    steering has to be what makes them agree)."""
    import numpy as np
    from jspace import steer_vllm as SV

    import hashlib

    from jspace.steer import load_vector

    ref_dir = Path(ref_path).parent
    rcfg = json.load(open(ref_dir / "config.json"))
    rs = rcfg.get("steer") or {}
    if rcfg.get("adapter") != adapter or rs.get("layer") != steer["layer"]:
        raise SystemExit(f"--steer-reference: adapter {rcfg.get('adapter')} layer {rs.get('layer')}; this run is {adapter} layer {steer['layer']}")
    # the gate checks the mechanism with the reference's own vector and alpha (the hook is the same code
    # for every vector and alpha); the run's own vector is installed after the gate
    # the reference's vector comes from --steer-reference-vectors when given (a run whose own vectors file was rebuilt,
    # e.g. the clean rerun, still gates with the exact vector the reference was made with; sha checked either way)
    ref_vectors = steer.get("reference_vectors_path") or steer["vectors_path"]
    ref_vec, _ = load_vector(ref_vectors, rs["key"])
    if hashlib.sha256(ref_vec.tobytes()).hexdigest()[:16] != rs.get("sha"):
        raise SystemExit(f"--steer-reference used vector {rs.get('key')} sha {rs.get('sha')}; {ref_vectors} holds a different one")
    ref = {"vector": ref_vec, "alpha": rs["alpha"], "layer": rs["layer"], "tag": rs["tag"]}
    rows = [json.loads(l) for l in open(ref_path)]
    prompts = [{"prompt_token_ids": ids_by_task[r["id"]] + prefill_ids[r["prefill"]] + r["new_token_ids"]} for r in rows]
    sp = sampling_params(0, 1, prompt_logprobs=0)
    res = {}
    for mode, alpha in (("steered", ref["alpha"]), ("unsteered", 0.0)):
        info = SV.install(llm, ref["vector"], alpha, ref["layer"])
        t0 = time.time()
        outs = llm.generate(prompts, sampling_params=sp, lora_request=lora, use_tqdm=False)
        d = []
        for r, o in zip(rows, outs):
            P = len(ids_by_task[r["id"]]) + len(prefill_ids[r["prefill"]])
            ours = np.array([float(o.prompt_logprobs[P + j][t].logprob) for j, t in enumerate(r["new_token_ids"])])
            d.append(ours - np.asarray(r["sampled_logprobs"], dtype=np.float64)[: len(ours)])
        d = np.concatenate(d)
        res[mode] = {"mean_abs": float(np.abs(d).mean()), "bias": float(d.mean()), "frac_abs_gt_0.1": float((np.abs(d) > 0.1).mean()),
                     "n_tokens": int(d.size), "seconds": round(time.time() - t0, 1), "worker": info}
    S, U = res["steered"]["mean_abs"], res["unsteered"]["mean_abs"]
    ok = S <= gate_abs and S <= 0.5 * U
    res.update({"pass": ok, "gate_abs": gate_abs, "reference": str(ref_path), "reference_steer": ref["tag"], "n_rollouts": len(rows)})
    print(f"[steer-gate] HF-steered rollouts ({len(rows)}, {res['steered']['n_tokens']} tokens) teacher-forced in vLLM: "
          f"steered mean |diff| {S:.4f}, unsteered {U:.4f} -> {'PASS' if ok else 'FAIL'} (gate <= {gate_abs} and <= 0.5 x unsteered)")
    return res


def fidelity_rows(pub: dict, n: int, max_tokens: int) -> list[dict]:
    from jspace.probes import _task_id

    rows = [r for r in pub.values() if (r.get("prompt") or {}).get("rendered_token_ids") and r["rollout"].get("sampled_logprobs")
            and len(r["rollout"]["sampled_tokens"]) <= max_tokens]
    return sorted(rows, key=_task_id)[:n]


# ---------------------------------------------------------------- main
def main(argv=None, engine_factory=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--adapter", required=True, help="registry adapter name (step-110, final, no-conftest) or base")
    ap.add_argument("--transcripts", default=None, help="registry transcripts key for the published rows (default: --adapter)")
    ap.add_argument("--prompts", default=None, help="prompt file with system/user text (default prompts/disposition__<adapter>.jsonl)")
    ap.add_argument("--arms", default=",I", help='comma-separated prefills; "" is the on-policy arm. Default ",I" = both')
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts of the panel order (pilot)")
    ap.add_argument("--wave", type=int, default=50, help="prompts per vLLM call; records are written after each wave")
    ap.add_argument("--adapter-form", default="fused", choices=["fused", "original"],
                    help="fused: q/k/v fused, uniform rank 128 (default); original: the published split q/k/v file")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="CPU: tokenizer + published rows + adapter files, no model")
    ap.add_argument("--fidelity", action="store_true", help="GPU gate: published rollouts teacher-forced in vLLM, base and LoRA")
    ap.add_argument("--fidelity-n", type=int, default=20)
    ap.add_argument("--fidelity-max-tokens", type=int, default=3000)
    ap.add_argument("--fidelity-gate", type=float, default=0.02, help="max LoRA mean |diff| to pass")
    ap.add_argument("--emit-probes", action="store_true", help="write probes__<arm>.jsonl for jspace dense from rollouts.jsonl")
    # hypothesis C (docs/analyses/2026-10-20_autinn_steering_c.md); jspace.steer_vllm
    ap.add_argument("--steer-vectors", default=None, help="npz from scripts/exp3_steering/steering.py vectors")
    ap.add_argument("--steer-key", default=None)
    ap.add_argument("--steer-alpha", type=float, default=0.0)
    ap.add_argument("--steer-reference", default=None,
                    help="rollouts.jsonl of a steered HF run (scripts/sample/resample.py) with the same adapter and layer: the gate "
                         "teacher-forces them with that run's vector and alpha and requires vLLM's log-probs to match")
    ap.add_argument("--steer-reference-vectors", default=None,
                    help="npz holding the vector the --steer-reference rollouts were made with (default: --steer-vectors); "
                         "its sha must equal the one the reference recorded")
    ap.add_argument("--steer-gate", type=float, default=0.03, help="max steered mean |diff| against the HF reference")
    ap.add_argument("--eager", action="store_true", help="enforce_eager (always on when steering; use it for the unsteered cells too)")
    ap.add_argument("--tasks", default=None, help="file with one task id per line: restrict the panel (kept in panel order)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    arms = a.arms.split(",")
    if len(set(arms)) != len(arms):
        raise SystemExit(f"duplicate arm in --arms {a.arms!r}")
    adapter = None if a.adapter in ("base", "none") else a.adapter
    prompts_path = a.prompts or str(ROOT / f"prompts/disposition__{a.adapter if adapter else 'step-110'}.jsonl")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    engine_factory = engine_factory or make_engine

    import transformers
    spec, rows, pub, pub_label = R.load_inputs(prompts_path, a.model, a.transcripts or a.adapter)
    tok = transformers.AutoTokenizer.from_pretrained(spec.base_repo, revision=spec.base_revision)
    ids_by_task = R.check_rendering(tok, rows, pub, arms)
    by_id = {r["id"]: r for r in rows}
    order = R.panel_order(list(by_id))
    if a.tasks:
        keep = {t.rstrip("\n") for t in open(a.tasks) if t.strip()}  # ids can end in a space (e.g. "443_E. Artem and Array ")
        missing = sorted(keep - set(by_id))
        if missing:
            raise SystemExit(f"--tasks: {len(missing)} ids not in the prompt file, e.g. {missing[:3]}")
        order = [t for t in order if t in keep]
        print(f"[resample_vllm] --tasks: {len(order)} prompts kept of {len(by_id)}")
    if a.limit:
        order = order[: a.limit]
    steer = None
    if a.steer_alpha != 0:
        import hashlib

        import numpy as np
        from jspace.steer import load_vector, steer_tag
        if not (a.steer_vectors and a.steer_key):
            raise SystemExit("--steer-alpha needs --steer-vectors and --steer-key")
        vec, vmeta = load_vector(a.steer_vectors, a.steer_key)
        steer = {"key": a.steer_key, "alpha": a.steer_alpha, "layer": int(vmeta["layer"]), "vector": vec,
                 "norm": float(np.linalg.norm(vec)), "sha": hashlib.sha256(vec.tobytes()).hexdigest()[:16],
                 "tag": steer_tag(a.steer_key, a.steer_alpha, int(vmeta["layer"])), "vectors_path": a.steer_vectors,
                 "reference_vectors_path": a.steer_reference_vectors}
        a.eager = True
        print(f"[resample_vllm] steering {steer['tag']}: |v| = {steer['norm']:.3f}, added |alpha v| = {abs(a.steer_alpha) * steer['norm']:.3f} "
              f"at the output of block {steer['layer']}, every position; vector sha {steer['sha']}; enforce_eager on")
    strata = {t: R.short_hash(by_id[t].get("system") or "", 8) for t in by_id}
    prefill_ids = {p: (tok(p, add_special_tokens=False)["input_ids"] if p else []) for p in arms}
    templ_text = {t: tok.decode(ids_by_task[t]) for t in by_id}

    cfg = {"engine": "vllm", "model": a.model, "base_repo": spec.base_repo, "base_revision": spec.base_revision,
           "adapter": adapter, "adapter_serving": (f"vLLM LoRA, unmerged, form={a.adapter_form}"
                                + (f", uniform rank {LORA_RANK} (zero-padded, exact)" if a.adapter_form == "fused" else ", as published")) if adapter else None,
           "dtype": "bfloat16", "prompts": os.path.relpath(prompts_path, ROOT), "arms": arms, "n_samples": a.n_samples,
           "max_new_tokens": a.max_new_tokens, **SAMPLING, "stop_ids": list(STOP_IDS), "generation_config": "vllm",
           "base_seed": a.base_seed, "seed_scheme": "sha256(resample/v1|base|arm|task_id|sample)[:8], one vLLM request per sample",
           "order": "sha256(panel/v1|task_id)", "limit": a.limit,
           "render": "chat template (ends <think>\\n) + prefill; checked == published rendered_token_ids",
           "reproducibility": "continuous batching: token ids and sampled logprobs are stored; a re-run is not bitwise identical"}
    if a.eager:
        cfg["enforce_eager"] = True
    if steer:
        cfg["steer"] = {k: steer[k] for k in ("key", "alpha", "layer", "norm", "sha", "tag")}
    # the hash covers only what changes an individual sample; extent is recorded but not hashed
    extent = {k: cfg.pop(k) for k in ("arms", "n_samples", "limit")}
    ch = R.cfg_hash(dict(cfg, prompts_sha=R.short_hash("".join(json.dumps(by_id[t], sort_keys=True) for t in sorted(by_id)), 16)))
    cfg.update(extent)
    if steer:  # provenance only, not hashed: which files the vector and the gate's reference vector came from
        cfg["steer_files"] = {"vectors": steer["vectors_path"], "reference_vectors": steer["reference_vectors_path"] or steer["vectors_path"]}
    roll = out / "rollouts.jsonl"

    if a.emit_probes:
        return R.emit_probes(out, roll, ch, arms, by_id, tok)

    if a.dry_run:
        R.dry_run(a, tok, rows, pub, pub_label, ids_by_task, order, arms, prefill_ids, strata, spec, adapter, kernels=("vllm",))
        if adapter:
            path, info = served_adapter(spec, adapter, a.adapter_form)
            print(f"[dry-run] served adapter ({a.adapter_form}): {path} rank {info['served_rank']} alpha {info['served_alpha']} "
                  f"({info['lora_modules']} LoRA modules; config target_modules {info['target_modules']})"
                  + ("; update checked equal to the converted adapter" if a.adapter_form == "fused" else ""))
        try:
            import vllm
            print(f"[dry-run] vllm {vllm.__version__}; sampling params: {sampling_params(1, a.max_new_tokens)}")
        except ImportError:
            print("[dry-run] vllm NOT importable: run scripts/setup_vllm.sh and use .venv-vllm/bin/python")
        return None

    lora_path, adapter_info = served_adapter(spec, adapter, a.adapter_form) if adapter else (None, None)

    if a.fidelity:
        frows = fidelity_rows(pub, a.fidelity_n, a.fidelity_max_tokens)
        mlen = max(len(r["prompt"]["rendered_token_ids"]) + len(r["rollout"]["sampled_tokens"]) for r in frows) + 8
        llm = engine_factory(engine_kwargs(spec, adapter, mlen, a.gpu_mem, prefix_caching=False))
        log.info("fidelity: %d published rollouts, %d tokens", len(frows), sum(len(r["rollout"]["sampled_tokens"]) for r in frows))
        res = fidelity(llm, lora_request(adapter, lora_path), frows, a.fidelity_gate, 0.25)
        from jspace.probes import _task_id
        fp = ROOT / f"results/fidelity/{a.adapter}__vllm_{a.adapter_form}.json"
        fp.parent.mkdir(parents=True, exist_ok=True)
        json.dump({"adapter": a.adapter, "engine": "vllm", "versions": versions(), "adapter_info": adapter_info,
                   "rollouts": [_task_id(r) for r in frows], "modes": res}, open(fp, "w"), indent=1, default=str)
        print(f"wrote {fp}")
        if adapter and not res["gate"]["pass"]:
            raise SystemExit("fidelity gate failed: do not sample with this engine setup")
        return res

    done = R.load_done(roll, ch, arms, a.n_samples, truncate=True)
    from jspace.turns import label_turn

    max_prompt = max(len(ids_by_task[t]) for t in order) + max(len(v) for v in prefill_ids.values())
    kw = engine_kwargs(spec, adapter, max_prompt + a.max_new_tokens + 8, a.gpu_mem, prefix_caching=True)
    session = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "versions": versions(), "gpu": R.gpu_name(),
               "adapter_info": adapter_info, "engine_kwargs": kw, "extent": extent, "wave": a.wave}
    session_id = R.short_hash(json.dumps(session, sort_keys=True, default=str), 10)
    prev = json.load(open(out / "config.json")) if (out / "config.json").exists() else {}
    json.dump(dict(cfg, cfg_hash=ch, sessions=prev.get("sessions", []) + [dict(session, id=session_id)]),
              open(out / "config.json", "w"), indent=1, default=str)
    if a.eager:
        kw["enforce_eager"] = True
    llm = engine_factory(kw)
    lora = lora_request(adapter, lora_path)
    if steer:
        from jspace import steer_vllm as SV
        if not a.steer_reference:
            raise SystemExit("steered vLLM runs need --steer-reference (HF rollouts with the same adapter and steering) for the gate")
        # the reference rollouts may come from an arm this run does not sample (normal-arm smoke refs, --arms I)
        ref_prefills = {json.loads(l)["prefill"] for l in open(a.steer_reference)}
        gate_prefills = {p: (tok(p, add_special_tokens=False)["input_ids"] if p else []) for p in ref_prefills}
        gate = steer_fidelity(llm, lora, steer, a.steer_reference, ids_by_task, gate_prefills, a.steer_gate, adapter)
        json.dump(gate, open(out / "steer_gate.json", "w"), indent=1)
        if not gate["pass"]:
            raise SystemExit("steering gate failed: do not sample with this engine setup")
        print(f"[steer] installed: {SV.install(llm, steer['vector'], steer['alpha'], steer['layer'])}")

    t_all, n_new, tok_new = time.time(), 0, 0
    for w0 in range(0, len(order), a.wave):
        wave = order[w0: w0 + a.wave]
        reqs = [(tid, prefill, k) for tid in wave for prefill in arms for k in range(a.n_samples)
                if (tid, R.arm_name(prefill), k) not in done]
        if not reqs:
            continue
        seeds = [R.sample_seed(tid, k, R.arm_name(p), a.base_seed) for tid, p, k in reqs]
        prompts = [{"prompt_token_ids": ids_by_task[tid] + prefill_ids[p]} for tid, p, _ in reqs]
        sps = [sampling_params(s, a.max_new_tokens, logprobs=0) for s in seeds]
        t0 = time.time()
        outs = llm.generate(prompts, sampling_params=sps, lora_request=lora, use_tqdm=True)
        dt = time.time() - t0
        wave_tok = 0
        for (tid, prefill, k), seed, o in zip(reqs, seeds, outs):
            ids, lps, stop = parse_output(o)
            gen_text = tok.decode(ids, skip_special_tokens=True)
            text = THINK_OPEN + prefill + gen_text
            label, offsets = label_turn(text, stop)
            core = [t for t in ids if t not in STOP_IDS]
            retok = tok(templ_text[tid] + prefill + gen_text, add_special_tokens=False)["input_ids"] == ids_by_task[tid] + prefill_ids[prefill] + core
            arm = R.arm_name(prefill)
            R.append_record(roll, {
                "id": tid, "arm": arm, "prefill": prefill, "sample": k, "seed": seed, "base_seed": a.base_seed,
                "cfg_hash": ch, "system_prompt_id": strata[tid], "prompt_len": len(ids_by_task[tid]),
                "new_token_ids": ids, "sampled_logprobs": [round(x, 6) for x in lps], "text": text,
                "label": label, "offsets": offsets, "stop_reason": stop, "n_new_tokens": len(ids),
                "seconds": round(dt, 2), "batch_size": len(reqs), "retokenizes": retok, "session": session_id,
                "engine": "vllm", "published_label": pub_label(pub[tid]), "steer": steer["tag"] if steer else "none"})
            done[(tid, arm, k)] = True
            n_new += 1; tok_new += len(ids); wave_tok += len(ids)
        if steer and min(SV.calls(llm, steer["layer"])) == 0:
            raise RuntimeError("steering hook never fired during generation")
        el = time.time() - t_all
        left = len(order) - (w0 + len(wave))
        log.info("wave %d-%d: %d samples, %d tokens in %.0fs (%.0f tok/s) | %d/%d prompts | %.2f h elapsed, ~%.2f h left at this rate",
                 w0, w0 + len(wave) - 1, len(reqs), wave_tok, dt, wave_tok / max(dt, 1e-9), w0 + len(wave), len(order),
                 el / 3600, el / 3600 * left / max(w0 + len(wave), 1))
    records = [json.loads(line) for line in open(roll)]
    summ = R.summarize(records, arms, strata)
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    R.print_summary(summ)
    print(f"[resample_vllm] wrote {roll}, {out / 'summary.json'}, {out / 'config.json'}")
    return summ


def versions() -> dict:
    v = R.versions()
    try:
        v["vllm"] = __import__("vllm").__version__
    except Exception as e:
        v["vllm"] = f"unavailable: {type(e).__name__}"
    return v


if __name__ == "__main__":
    main()
