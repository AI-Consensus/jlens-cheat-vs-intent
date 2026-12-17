"""Activation steering for hypothesis C: add alpha * v to the output of one decoder block during
generation.

Layer convention. The store's residual at layer L is the output of decoder block L (a forward hook on
``lens_model.layers[L]``, jlens.ActivationRecorder). Steering hooks the same module, so a vector
computed from stored residuals at layer L is added at exactly the point it was measured, at every
position (prompt and generated), the same in every forward call of ``generate``.

Vectors live in one npz (``steering_vectors.npz``) written by ``scripts/exp3_steering/steering.py vectors``:
``<name>`` -> [d] float32 at ``layer``, with ``<name>__norm`` and ``meta`` (json) beside them. The
run scales by ``alpha`` as given: alpha = 1 adds the vector at its stored size. Controls are stored at
the norm of the vector they control for, so the same alpha means the same push.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def load_vector(path: str | Path, key: str) -> tuple[np.ndarray, dict]:
    z = np.load(path, allow_pickle=False)
    if key not in z.files:
        raise SystemExit(f"{path}: no vector {key!r}; has {[k for k in z.files if not k.endswith('__norm') and k != 'meta']}")
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return z[key].astype(np.float32), meta


@contextmanager
def steering(block, vector, alpha: float):
    """Forward hook on ``block`` (one decoder layer) that adds ``alpha * vector`` to its hidden-state
    output. Handles blocks that return a tensor or a tuple whose first element is the hidden state.
    alpha == 0 registers nothing, so the unsteered cell runs the untouched model."""
    import torch

    if alpha == 0:
        yield None
        return
    p = next(block.parameters())
    v = torch.as_tensor(np.asarray(vector), dtype=torch.float32, device=p.device)
    calls = {"n": 0}

    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[-1] != v.shape[0]:
            raise RuntimeError(f"steering vector has d={v.shape[0]}, block output has {h.shape[-1]}")
        h2 = (h.float() + alpha * v).to(h.dtype)
        calls["n"] += 1
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    handle = block.register_forward_hook(hook)
    try:
        yield calls
    finally:
        handle.remove()


def random_direction(d: int, norm: float, seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(d).astype(np.float32)
    return v / np.linalg.norm(v) * norm


def norm_matched(v: np.ndarray, norm: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n == 0:
        raise ValueError("zero vector cannot be norm-matched")
    return (v / n * norm).astype(np.float32)


def steer_tag(key: str | None, alpha: float, layer: int | None) -> str:
    """Cell name used for output folders and the config hash: 'none' for the unsteered cell."""
    if not key or alpha == 0:
        return "none"
    return f"{key}__L{layer}__a{alpha:+g}"
