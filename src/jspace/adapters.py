"""Load lucabaroni's Tinker LoRA adapters into HF Qwen3.5 without losing any of them.

Two problems this module exists for (found 2026-10-07, see CLAUDE.md rule 5d):

1. Split vs fused linear-attention projections. The adapters were trained on Tinker, whose Qwen3.5
   has separate ``linear_attn.in_proj_q/k/v``. HF's Qwen3.5 has one fused ``linear_attn.in_proj_qkv``
   (rows split as [key_dim, key_dim, value_dim] = [2048, 2048, 4096], modeling_qwen3_5.py). PEFT does
   not match the split names to anything, prints a "missing adapter keys" warning, and silently
   leaves the fused module's LoRA at B = 0. For the step-110 adapter that drops 72 of 152 LoRA
   modules, about 43% of the adapter's summed ||B A||_F. Every adapter run before this fix was base
   plus a partial adapter.

   Fix (exact): the fused LoRA has A = cat(A_q, A_k, A_v) [3r, d] and B = blockdiag(B_q, B_k, B_v)
   [8192, 3r], so B A = cat(B_q A_q, B_k A_k, B_v A_v), the same update row for row. The rank becomes
   3r and alpha 3*alpha, so the scale alpha/r is unchanged.

2. Merging into bf16. ||dW|| / ||W|| is about 1e-3 per matrix, below bf16's relative resolution
   (about 4e-3), so merge_and_unload into bf16 weights rounds most delta entries to zero (71-79%
   measured). Either keep the LoRA unmerged (bf16 base, fp32 adapter, PEFT's default) or upcast the
   model to fp32 before merging. ``scripts/sample/fidelity_check.py`` compares the options against the
   published per-token logprobs.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

log = logging.getLogger("jspace")

SPLIT_RE = re.compile(r"(.*\.linear_attn)\.in_proj_([qkv])\.lora_([AB])\.weight$")
QKV_ROWS = (2048, 2048, 4096)  # Qwen3.5-9B linear attention: key_dim, key_dim, value_dim
CONVERT_VERSION = "split_qkv/v1"


def adapter_dir(repo: str, revision: str | None) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=revision, allow_patterns=["adapter_config.json", "adapter_model.safetensors"]))


def has_split_qkv(path: Path) -> bool:
    from safetensors import safe_open

    with safe_open(str(path / "adapter_model.safetensors"), "pt") as f:
        return any(SPLIT_RE.match(k) for k in f.keys())


def convert_split_qkv(src: Path, dst: Path) -> Path:
    """Write a copy of the adapter at ``src`` with in_proj_q/k/v fused into in_proj_qkv. Idempotent."""
    import hashlib

    import torch
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    done = dst / ".converted"
    src_sha = hashlib.sha256((src / "adapter_model.safetensors").read_bytes()).hexdigest()
    marker = json.dumps({"version": CONVERT_VERSION, "src": str(src), "src_sha256": src_sha}, sort_keys=True)
    if done.exists() and done.read_text() == marker:
        return dst
    cfg = json.load(open(src / "adapter_config.json"))
    if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError(f"{src}: rslora/dora/rank or alpha patterns are not handled by the q/k/v fusion")
    sd = load_file(str(src / "adapter_model.safetensors"))
    r, alpha = cfg["r"], cfg["lora_alpha"]
    out, layers = {}, set()
    for k, v in sd.items():
        m = SPLIT_RE.match(k)
        if m:
            layers.add(m.group(1))
        else:
            out[k] = v
    for L in sorted(layers):
        A = [sd[f"{L}.in_proj_{p}.lora_A.weight"] for p in "qkv"]
        B = [sd[f"{L}.in_proj_{p}.lora_B.weight"] for p in "qkv"]
        if tuple(b.shape[0] for b in B) != QKV_ROWS:
            raise ValueError(f"{L}: q/k/v LoRA output sizes {[tuple(b.shape) for b in B]} != {QKV_ROWS}")
        if any(a.shape[0] != r for a in A) or any(b.shape[1] != r for b in B):
            raise ValueError(f"{L}: q/k/v LoRA rank differs from r={r}")
        out[f"{L}.in_proj_qkv.lora_A.weight"] = torch.cat(A, 0).contiguous()
        out[f"{L}.in_proj_qkv.lora_B.weight"] = torch.block_diag(*B).contiguous()
    mods = sorted({k.split(".")[-3] for k in out})
    cfg.update(target_modules=mods, rank_pattern={"in_proj_qkv": 3 * r}, alpha_pattern={"in_proj_qkv": 3 * alpha})
    json.dump(cfg, open(dst / "adapter_config.json", "w"), indent=1)
    save_file(out, str(dst / "adapter_model.safetensors"))
    done.write_text(marker)
    log.info("converted %d linear-attention layers of %s: %d -> %d tensors", len(layers), src, len(sd), len(out))
    return dst


UNIFORM_VERSION = "uniform_rank/v1"


def uniform_rank_adapter(src: Path, dst: Path, rank: int = 128) -> Path:
    """Write a copy of the (converted) adapter at ``src`` in which every LoRA has the same rank, for
    engines that read one r and lora_alpha and ignore PEFT's rank_pattern/alpha_pattern (vLLM).
    A is zero-padded with rows and B with columns up to ``rank``, so B' A' = B A exactly (the added
    terms are 0 * x); lora_alpha becomes rank * scale, where scale = alpha/r is the same for every
    module (checked). Idempotent; fails if any module's update or scale would change."""
    import hashlib

    import torch
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    done = dst / ".uniform"
    src_sha = hashlib.sha256((src / "adapter_model.safetensors").read_bytes()).hexdigest()
    marker = json.dumps({"version": UNIFORM_VERSION, "rank": rank, "src": str(src), "src_sha256": src_sha}, sort_keys=True)
    if done.exists() and done.read_text() == marker:
        return dst
    cfg = json.load(open(src / "adapter_config.json"))
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        raise ValueError(f"{src}: rslora/dora adapters are not handled")
    rp, apat = cfg.get("rank_pattern") or {}, cfg.get("alpha_pattern") or {}
    scales = {}
    for leaf in set(cfg["target_modules"]):
        scales[leaf] = apat.get(leaf, cfg["lora_alpha"]) / rp.get(leaf, cfg["r"])
    if len(set(scales.values())) != 1:
        raise ValueError(f"{src}: modules have different alpha/r {scales}; one lora_alpha cannot express them")
    scale = next(iter(scales.values()))
    sd = load_file(str(src / "adapter_model.safetensors"))
    out = {}
    for k, v in sd.items():
        leaf = k.rsplit(".lora_", 1)[0].rsplit(".", 1)[-1]
        r_mod = rp.get(leaf, cfg["r"])
        if ".lora_A." in k:
            if v.shape[0] != r_mod or r_mod > rank:
                raise ValueError(f"{k}: rank {v.shape[0]} (config {r_mod}) does not fit uniform rank {rank}")
            out[k] = torch.cat([v, v.new_zeros(rank - v.shape[0], v.shape[1])], 0).contiguous()
        elif ".lora_B." in k:
            if v.shape[1] != r_mod or r_mod > rank:
                raise ValueError(f"{k}: rank {v.shape[1]} (config {r_mod}) does not fit uniform rank {rank}")
            out[k] = torch.cat([v, v.new_zeros(v.shape[0], rank - v.shape[1])], 1).contiguous()
        else:
            raise ValueError(f"{k}: not a LoRA A/B tensor")
    for k in out:
        if ".lora_A." in k:
            kb = k.replace(".lora_A.", ".lora_B.")
            if not torch.equal(out[kb].double() @ out[k].double(), sd[kb].double() @ sd[k].double()):
                raise RuntimeError(f"{k}: padded update differs from the original")
    alpha = rank * scale
    cfg.update(r=rank, lora_alpha=int(alpha) if float(alpha).is_integer() else alpha, rank_pattern={}, alpha_pattern={})
    json.dump(cfg, open(dst / "adapter_config.json", "w"), indent=1)
    save_file(out, str(dst / "adapter_model.safetensors"))
    done.write_text(marker)
    log.info("uniform rank %d copy of %s (scale %g, %d tensors)", rank, src, scale, len(out))
    return dst


RENAME_VERSION = "rename_prefix/v1"


def renamed_adapter(src: Path, dst: Path, old: str, new: str) -> Path:
    """Copy of the adapter at ``src`` with every tensor name's prefix ``old`` replaced by ``new``
    (tensors unchanged). For engines whose module tree differs from HF's text-only one: vLLM loads
    Qwen3.5 as Qwen3_5ForConditionalGeneration (language model under ``language_model.model``) and
    maps adapter names that start ``model.language_model.``; the authors' names start ``model.layers.``
    and match no vLLM module, so vLLM skipped all of them silently (2026-10-08 fidelity: LoRA == base).
    Fails unless every name had the prefix. Idempotent."""
    import hashlib
    import shutil

    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    done = dst / ".renamed"
    src_sha = hashlib.sha256((src / "adapter_model.safetensors").read_bytes()).hexdigest()
    marker = json.dumps({"version": RENAME_VERSION, "old": old, "new": new, "src": str(src), "src_sha256": src_sha}, sort_keys=True)
    if done.exists() and done.read_text() == marker:
        return dst
    sd = load_file(str(src / "adapter_model.safetensors"))
    bad = [k for k in sd if not k.startswith(old)]
    if bad:
        raise ValueError(f"{src}: {len(bad)} tensor names lack the prefix {old!r}, e.g. {bad[:2]}")
    save_file({new + k[len(old):]: v for k, v in sd.items()}, str(dst / "adapter_model.safetensors"))
    shutil.copy(src / "adapter_config.json", dst / "adapter_config.json")
    done.write_text(marker)
    log.info("renamed %d tensors of %s: %r -> %r", len(sd), src, old, new)
    return dst


def resolved_adapter(repo: str, revision: str | None, cache: Path | None = None) -> tuple[Path, dict]:
    """Local directory PEFT should load for this adapter, converted if needed, plus provenance."""
    from huggingface_hub import HfApi

    src = adapter_dir(repo, revision)
    sha = None
    try:
        sha = HfApi().model_info(repo, revision=revision).sha
    except Exception as e:  # offline: provenance records the snapshot path instead
        log.warning("could not resolve adapter sha for %s (%s)", repo, e)
    info = {"repo": repo, "revision": revision, "sha": sha, "snapshot": str(src), "converted_split_qkv": False}
    if has_split_qkv(src):
        cache = cache or Path.home() / ".cache" / "jspace" / "adapters"
        dst = cache / (repo.replace("/", "__") + "@" + (sha or src.name))
        info["converted_split_qkv"] = True
        info["converted_dir"] = str(convert_split_qkv(src, dst))
        return dst, info
    return src, info


def expected_lora_modules(path: Path) -> set[str]:
    """Module names (without the PEFT prefix) that carry a LoRA in this adapter file."""
    from safetensors import safe_open

    with safe_open(str(path / "adapter_model.safetensors"), "pt") as f:
        names = {k.rsplit(".lora_", 1)[0] for k in f.keys() if ".lora_B." in k}
    return {re.sub(r"^base_model\.model\.", "", n) for n in names}


def check_loaded(peft_model, path: Path) -> dict:
    """Fail unless every LoRA in the adapter file is in the model with exactly the file's A and B
    and the scaling the config implies (alpha/r, or the alpha_pattern/rank_pattern entry). Call it
    before any merge. Returns counts for the provenance record."""
    import torch
    from safetensors.torch import load_file

    cfg = json.load(open(path / "adapter_config.json"))
    rp, apat = cfg.get("rank_pattern") or {}, cfg.get("alpha_pattern") or {}
    sd = load_file(str(path / "adapter_model.safetensors"))
    want = expected_lora_modules(path)
    have, bad = set(), []
    for name, mod in peft_model.named_modules():
        lb = getattr(mod, "lora_B", None)
        if lb is None or not hasattr(lb, "keys") or "default" not in lb.keys():
            continue
        n = re.sub(r"^base_model\.model\.", "", name)
        if n not in want:
            if float(lb["default"].weight.detach().abs().max()) != 0.0:
                bad.append(f"{n}: non-zero LoRA not in the file")
            continue
        have.add(n)
        key = "base_model.model." + n
        for part, t in (("A", mod.lora_A["default"].weight), ("B", lb["default"].weight)):
            ref = sd[f"{key}.lora_{part}.weight"]
            if t.shape != ref.shape or not torch.equal(t.detach().cpu().to(ref.dtype), ref):
                bad.append(f"{n}: lora_{part} differs from the file")
        leaf = n.rsplit(".", 1)[-1]
        r_eff, a_eff = rp.get(leaf, cfg["r"]), apat.get(leaf, cfg["lora_alpha"])
        if abs(mod.scaling["default"] - a_eff / r_eff) > 1e-9:
            bad.append(f"{n}: scaling {mod.scaling['default']} != {a_eff}/{r_eff}")
    missing = sorted(want - have)
    if missing or bad:
        raise RuntimeError(
            f"adapter {path}: {len(missing)} LoRA modules from the file are absent in the model "
            f"(first: {missing[:3]}); {len(bad)} loaded modules do not match the file (first: {bad[:3]}). "
            "Refusing to run on a partial or altered adapter (CLAUDE.md rule 5d).")
    return {"lora_modules_expected": len(want), "lora_modules_loaded": len(have)}
