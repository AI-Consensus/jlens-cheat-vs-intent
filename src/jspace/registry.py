from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = REPO_ROOT / "configs" / "models.yaml"


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    raw: dict[str, Any]

    @property
    def base_repo(self) -> str:
        return self.raw["base"]["repo"]

    @property
    def base_revision(self) -> str | None:
        return self.raw["base"].get("revision")

    @property
    def adapters(self) -> dict[str, dict[str, Any]]:
        return self.raw.get("adapters") or {}

    def adapter(self, name: str | None) -> dict[str, Any] | None:
        if name in (None, "", "base", "none"):
            return None
        try:
            return self.adapters[name]
        except KeyError as e:
            raise KeyError(
                f"unknown adapter {name!r} for {self.alias}; known: {sorted(self.adapters)}"
            ) from e

    def lens(self, kind: str) -> tuple[str, str]:
        lenses = self.raw.get("lenses")
        if not lenses or kind not in lenses:
            raise KeyError(f"no {kind!r} lens registered for {self.alias}; fit one with `jspace fit`")
        return lenses["repo"], lenses[kind]


class Registry:
    def __init__(self, data: dict[str, Any]):
        self._data = data

    def __getitem__(self, alias: str) -> ModelSpec:
        try:
            return ModelSpec(alias, self._data[alias])
        except KeyError as e:
            raise KeyError(f"unknown model alias {alias!r}; known: {sorted(self._data)}") from e

    def aliases(self) -> list[str]:
        return sorted(self._data)


def load_registry(path: str | os.PathLike | None = None) -> Registry:
    p = Path(path or os.environ.get("JSPACE_REGISTRY", DEFAULT_REGISTRY))
    with open(p) as f:
        return Registry(yaml.safe_load(f))
