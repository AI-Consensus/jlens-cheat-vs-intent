"""jspace: J-space / R-space readouts of reward-hacking model organisms.

Thin layer over ``jlens`` (external/jacobian-lens) that adds:
  * a model/adapter/lens registry (configs/models.yaml)
  * base + LoRA-adapter loading with the residual stream exposed to jlens
  * batched readouts with per-layer top-k lexicon hit counts, so checkpoints
    along an RL run can be compared with a fixed lens.
"""

from jspace.registry import Registry, load_registry

__all__ = ["Registry", "load_registry"]
