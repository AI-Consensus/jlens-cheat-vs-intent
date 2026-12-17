"""Steering inside vLLM (scripts/sample/resample_vllm.py --steer-*): the same addition as jspace.steer,
alpha * v on the output of decoder block L, installed in the engine's worker with ``LLM.apply_model``.

Why eager mode. vLLM compiles the model (torch.compile) and captures CUDA graphs at engine start; a
forward hook registered afterwards is not part of those graphs and can be skipped without an error.
A steered engine is therefore built with ``enforce_eager=True``, and the run is gated on its output,
not on the hook firing: ``steer_fidelity`` teacher-forces rollouts that the HF path generated *with
the same steering* and requires vLLM's steered log-probs to match them and the unsteered ones not to.

vLLM decoder layers return ``(hidden_states, residual)``; the residual stream after the block is their
sum (the next block's input norm adds them). Adding alpha * v to ``hidden_states`` therefore adds it
to the stream exactly as the HF hook adds it to the block output.
"""
from __future__ import annotations

import functools

import numpy as np


def _find_layers(model):
    """The decoder block list: the longest ModuleList whose name ends in 'layers'."""
    import torch

    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and name.endswith("layers") and (best is None or len(mod) > len(best[1])):
            best = (name, mod)
    if best is None:
        raise RuntimeError("no decoder layer list found in the vLLM model")
    return best


def _install(model, vector, alpha: float, layer: int) -> dict:
    import torch

    name, layers = _find_layers(model)
    block = layers[layer]
    for h in list(getattr(block, "_jspace_steer_handles", [])):
        h.remove()
    p = next(block.parameters())
    v = torch.as_tensor(np.asarray(vector), dtype=torch.float32, device=p.device)
    state = {"calls": 0}

    def hook(_m, _i, out):
        if isinstance(out, tuple):
            h = out[0]
            state["calls"] += 1
            return ((h.float() + alpha * v).to(h.dtype),) + tuple(out[1:])
        state["calls"] += 1
        return (out.float() + alpha * v).to(out.dtype)

    handles = [] if alpha == 0 else [block.register_forward_hook(hook)]
    block._jspace_steer_handles = handles
    block._jspace_steer_state = state
    return {"layers_module": name, "n_layers": len(layers), "layer": layer, "alpha": alpha, "installed": bool(handles),
            "block": type(block).__name__}


def _calls(model, layer: int) -> int:
    _, layers = _find_layers(model)
    return int(getattr(layers[layer], "_jspace_steer_state", {"calls": 0})["calls"])


def install(llm, vector, alpha: float, layer: int) -> list[dict]:
    """Install (or, with alpha 0, remove) the steering hook in every worker; returns per-worker info."""
    return llm.apply_model(functools.partial(_install, vector=np.asarray(vector, np.float32), alpha=float(alpha), layer=int(layer)))


def calls(llm, layer: int) -> list[int]:
    return llm.apply_model(functools.partial(_calls, layer=int(layer)))
