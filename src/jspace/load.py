"""Load base model (+ optional LoRA adapter) and a J/R lens."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch

from jspace.registry import ModelSpec

log = logging.getLogger("jspace")


@dataclass
class Loaded:
    hf_model: Any
    tokenizer: Any
    lens_model: Any  # jlens.LensModel
    spec: ModelSpec
    adapter: str | None
    adapter_info: dict | None = None  # repo, sha, converted_split_qkv, merge mode, LoRA module counts


def load_model(
    spec: ModelSpec,
    adapter: str | None = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str | dict | None = None,
    merge: bool | str = "none",
) -> Loaded:
    """Load base (+ adapter) and wrap it for the lens.

    ``merge`` (adapter only): "none" (default) keeps the LoRA unmerged on the bf16 base (fp32 adapter
    weights, as PEFT loads them), so a checkpoint run and a base run share identical base weights and
    differ only by the LoRA; "fp32" upcasts the model to float32 and merges the LoRA (exact; ~36 GB
    for 9B; a base run to compare with must then also be float32); "bf16"
    (or True) is the old behaviour, merging into bf16 weights, which rounds away most of the delta
    and is kept only for the fidelity comparison (scripts/sample/fidelity_check.py). Split q/k/v adapters
    are converted first (jspace.adapters), and every LoRA module is checked against the adapter file
    (tensors and scaling) before any merge.
    """
    import jlens
    import transformers

    mode = {True: "bf16", False: "none"}.get(merge, merge)
    if mode not in ("fp32", "none", "bf16"):
        raise ValueError(f"merge={merge!r}: use 'fp32', 'none' or 'bf16'")
    if mode == "fp32":
        dtype = torch.float32  # base runs too, so an fp32 checkpoint run has a matching base run
    elif mode == "bf16" and dtype != torch.bfloat16:
        raise ValueError("merge='bf16' needs dtype bfloat16")
    if device_map is None:
        # accelerate's "auto" placement is only worth it on CUDA; on CPU/MPS it
        # wraps every module in hooks and is ~100x slower for readouts.
        device_map = "auto" if torch.cuda.is_available() else None
    kw: dict[str, Any] = dict(dtype=dtype)
    if device_map is not None:
        kw["device_map"] = device_map
    if spec.base_revision:
        kw["revision"] = spec.base_revision
    log.info("loading base %s (rev=%s)", spec.base_repo, spec.base_revision)
    hf = transformers.AutoModelForCausalLM.from_pretrained(spec.base_repo, **kw)
    tok = transformers.AutoTokenizer.from_pretrained(spec.base_repo, revision=spec.base_revision)

    ad = spec.adapter(adapter)
    adapter_info = None
    if ad is not None:
        from peft import PeftModel

        from jspace.adapters import check_loaded, resolved_adapter

        path, adapter_info = resolved_adapter(ad["repo"], ad.get("revision"))
        log.info("loading LoRA adapter %s from %s (merge=%s)", ad["repo"], path, mode)
        hf = PeftModel.from_pretrained(hf, str(path))
        adapter_info.update(check_loaded(hf, path), merge=mode)
        if mode in ("fp32", "bf16"):
            # jlens hooks the residual blocks by attribute path; merging removes
            # the PEFT wrapper so the default HF layouts resolve unchanged.
            hf = hf.merge_and_unload()
        else:
            # unmerged: hand jlens the HF model inside the PEFT wrapper; its Linear modules carry
            # the LoRA, the layer paths are the HF ones
            hf = hf.get_base_model()
    hf.eval()
    adapter_info = dict(adapter_info or {}, merge=mode if ad is not None else None,
                        param_dtypes=sorted({str(p.dtype) for p in hf.parameters()}))
    for p in hf.parameters():
        p.requires_grad_(False)

    lens_model = jlens.from_hf(hf, tok)
    return Loaded(hf, tok, lens_model, spec, adapter, adapter_info)


def load_lens(spec: ModelSpec, kind: str = "r", *, path: str | None = None):
    """``kind`` is 'j' or 'r' (or 'logit' for the no-transport baseline)."""
    import jlens

    if path:
        return jlens.JacobianLens.from_pretrained(path)
    repo, filename = spec.lens(kind)
    log.info("loading %s-lens %s/%s", kind, repo, filename)
    try:
        return jlens.JacobianLens.from_pretrained(repo, filename=filename)
    except Exception as e:  # provenance dict may trip weights_only=True
        log.warning("weights_only load failed (%s); retrying permissively", e)
        from huggingface_hub import hf_hub_download

        ckpt = torch.load(
            hf_hub_download(repo, filename), map_location="cpu", weights_only=False
        )
        return jlens.JacobianLens(
            jacobians=ckpt["J"], n_prompts=ckpt["n_prompts"], d_model=ckpt["d_model"]
        )
