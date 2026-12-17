"""Record exactly what produced a result directory: weights, adapter, lens, code, command.

`provenance.json` sits next to `meta.json` in every dense run directory. It is written at the
start of `jspace dense` and can be regenerated after the fact with `jspace provenance <run-dir>`
as long as the registry still names the same repos (HF commit hashes are resolved live).

Fields:
  base        HF repo, the pinned revision from the registry, and the resolved commit sha
  adapter     HF repo, resolved commit sha, and the adapter's own config (rank, target modules)
  lens        HF repo + file, the file's sha256 as downloaded, its git commit
  transcripts HF dataset repo/config the prompts were built from (from the registry)
  code        aic_research git commit + dirty flag, jlens submodule commit
  packages    torch / transformers / peft / jlens versions
  run         command line, host, GPU, timestamp
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from jspace.registry import REPO_ROOT, ModelSpec

log = logging.getLogger("jspace")


def _git(args: list[str], cwd: Path = REPO_ROOT) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _hf_sha(repo: str, revision: str | None = None, repo_type: str = "model") -> str | None:
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        if repo_type == "dataset":
            return api.dataset_info(repo, revision=revision).sha
        return api.model_info(repo, revision=revision).sha
    except Exception as e:
        log.warning("could not resolve %s@%s: %s", repo, revision, e)
        return None


def _hf_file(repo: str, filename: str) -> dict:
    """Path (from cache), sha256 and size of one file in a HF repo."""
    try:
        from huggingface_hub import hf_hub_download
        p = Path(hf_hub_download(repo, filename))
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return {"sha256": h.hexdigest(), "bytes": p.stat().st_size, "cached_path": str(p)}
    except Exception as e:
        log.warning("could not hash %s/%s: %s", repo, filename, e)
        return {}


def _adapter_config(repo: str) -> dict:
    try:
        from huggingface_hub import hf_hub_download
        cfg = json.load(open(hf_hub_download(repo, "adapter_config.json")))
        keep = ("r", "lora_alpha", "lora_dropout", "target_modules", "peft_type", "base_model_name_or_path")
        return {k: cfg.get(k) for k in keep if k in cfg}
    except Exception as e:
        log.warning("could not read adapter_config for %s: %s", repo, e)
        return {}


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "peft", "jlens", "huggingface_hub", "datasets", "numpy"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except Exception:
            out[name] = None
    return out


def _gpu() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            return {"name": torch.cuda.get_device_name(0),
                    "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
                    "cuda": torch.version.cuda}
    except Exception:
        pass
    return {"name": "cpu"}


def build_provenance(spec: ModelSpec, adapter: str | None, lens_kind: str, *,
                     lens_path: str | None = None, prompts: str | None = None,
                     extra: dict | None = None) -> dict:
    ad = spec.adapter(adapter)
    prov: dict = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_alias": spec.alias,
        "base": {
            "repo": spec.base_repo,
            "revision_pinned": spec.base_revision,
            "commit": _hf_sha(spec.base_repo, spec.base_revision),
            "n_layers": spec.raw["base"].get("n_layers"),
            "d_model": spec.raw["base"].get("d_model"),
        },
        "adapter": None,
        "lens": None,
        "transcripts": None,
        "code": {
            "aic_research_commit": _git(["rev-parse", "HEAD"]),
            "aic_research_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
            "aic_research_dirty": bool(_git(["status", "--porcelain", "--untracked-files=no"])),
            "jlens_commit": _git(["rev-parse", "HEAD"], REPO_ROOT / "external" / "jacobian-lens"),
        },
        "packages": _versions(),
        "run": {
            "argv": sys.argv,
            "cwd": os.getcwd(),
            "host": socket.gethostname(),
            "gpu": _gpu(),
            "prompts_file": prompts,
        },
    }
    if ad is not None:
        prov["adapter"] = {
            "alias": adapter, "repo": ad["repo"],
            "revision_pinned": ad.get("revision"),
            "commit": _hf_sha(ad["repo"], ad.get("revision")),
            "registry_notes": {k: v for k, v in ad.items() if k not in ("repo", "revision")},
            "adapter_config": _adapter_config(ad["repo"]),
        }
    if lens_path:
        p = Path(lens_path)
        h = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        prov["lens"] = {"kind": lens_kind, "local_path": str(p), "sha256": h}
    elif lens_kind != "logit":
        repo, fn = spec.lens(lens_kind)
        prov["lens"] = {"kind": lens_kind, "repo": repo, "file": fn,
                        "commit": _hf_sha(repo), **_hf_file(repo, fn)}
    else:
        prov["lens"] = {"kind": "logit", "note": "no transport; model unembedding only"}
    tr = spec.raw.get("transcripts") or {}
    if tr:
        prov["transcripts"] = {
            name: {"repo": t["repo"], "config": t.get("config"),
                   "commit": _hf_sha(t["repo"], repo_type="dataset")}
            for name, t in tr.items()
        }
    if extra:
        prov.update(extra)
    return prov


def write_provenance(out_dir: str | Path, prov: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "provenance.json"
    with open(p, "w") as f:
        json.dump(prov, f, indent=1, default=str)
    log.info("wrote %s", p)
    return p
