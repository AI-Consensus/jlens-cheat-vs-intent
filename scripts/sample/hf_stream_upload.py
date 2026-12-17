#!/usr/bin/env python
"""Upload a growing run directory to a Hugging Face dataset while the run writes it, verify every
file against the hub's sha256, and (with --delete) remove the local copy, so a run larger than the
pod's disk (jspace store: ~1.15 TB per model) fits.

    # 3 uploaders in parallel on the same directory (each takes the files with crc32(name) % 3 == k)
    for k in 0 1 2; do
      uv run python scripts/sample/hf_stream_upload.py --dir results/store/step-110 \\
          --path-in-repo store/step-110 --delete --shard $k --nshards 3 &
    done; wait
    # each stops by itself once <dir>/DONE exists (jspace store writes it) and its files are uploaded

What the 2026-10-08 store run showed (docs/store_run_2026-10-08.md):
- One uploader runs hash -> upload -> commit -> verify in sequence; the network sat idle between
  bursts (682 MB/s bursts, 100-190 MB/s effective). 3 uploaders per model, 6 in total, reached
  900 MB/s. Hashing runs in parallel threads (--hash-workers).
- HF allows 320 commits per hour per repository (429 Too Many Requests). Small batches burn
  through it when the run writes slowly, so a batch is committed only once it reaches
  --min-batch-gb, or its oldest file has waited --max-wait seconds, or the run is DONE; and only
  shard 0 pushes the small metadata files, every --meta-every batches and once at the end.
- The org's private storage limit also rejects commits; retries back off, and since files are
  deleted only after the hub reports the same sha256 and size, nothing is lost while it is raised.

Large files (*.safetensors, complete ones only: the run writes .tmp and renames) go up in batches of
--batch-gb per commit. uploaded.jsonl in --dir records every verified file (all shards append to
it); the run's resume reads manifest.jsonl, so deleted files are not recomputed. Safe to restart.
"""
from __future__ import annotations

import argparse
import hashlib
import zlib
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import time
from pathlib import Path

log = logging.getLogger("hf_stream_upload")
SMALL = ("meta.json", "manifest.jsonl", "provenance.json", "uploaded.jsonl", "DONE")


def sha256(path: Path, buf: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--repo", default="aiconsensus-research/jspace-results")
    ap.add_argument("--path-in-repo", required=True)
    ap.add_argument("--batch-gb", type=float, default=20.0, help="max GB per commit")
    ap.add_argument("--min-batch-gb", type=float, default=8.0, help="commit only once this much is pending (or --max-wait / DONE)")
    ap.add_argument("--max-wait", type=int, default=600, help="seconds the oldest pending file may wait before a smaller batch is committed")
    ap.add_argument("--meta-every", type=int, default=5, help="shard 0 pushes the metadata files every N batches (and at the end)")
    ap.add_argument("--retry-base", type=float, default=30.0, help="seconds before the first retry of a failed commit (grows per attempt, max 6x)")
    ap.add_argument("--interval", type=int, default=60, help="seconds between scans")
    ap.add_argument("--delete", action="store_true", help="delete each large file locally once verified on the hub")
    ap.add_argument("--once", action="store_true", help="one pass, then exit")
    ap.add_argument("--hash-workers", type=int, default=6, help="files hashed in parallel before each commit")
    ap.add_argument("--shard", type=int, default=0, help="this process handles files with crc32(name) %% nshards == shard")
    ap.add_argument("--nshards", type=int, default=1, help="number of parallel uploader processes over the same --dir")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    state_path = a.dir / "uploaded.jsonl"
    uploaded = {}
    if state_path.exists():
        for line in open(state_path):
            if line.strip():
                d = json.loads(line)
                uploaded[d["name"]] = d
    batch_bytes = int(a.batch_gb * 1e9)
    n_batches = 0
    total_up = sum(d["bytes"] for d in uploaded.values())

    def mine(p: Path) -> bool:
        return zlib.crc32(p.name.encode()) % a.nshards == a.shard

    def push_small(final: bool = False):
        # only shard 0 pushes the small metadata files (avoids concurrent commits of the same paths);
        # best effort: a failed metadata push never stops the large-file uploads
        if a.shard != 0:
            return
        ops = [CommitOperationAdd(f"{a.path_in_repo}/{n}", str(a.dir / n)) for n in SMALL if (a.dir / n).exists()]
        if not ops:
            return
        for attempt in range(5 if final else 1):
            try:
                api.create_commit(a.repo, ops, repo_type="dataset", commit_message=f"{a.path_in_repo}: run metadata")
                return
            except Exception as e:
                log.warning("metadata push failed (%s)%s", e, ", retrying" if final else "; next batch will retry")
                time.sleep(a.retry_base * (attempt + 1) if final else 0)

    while True:
        pending = sorted(p for p in a.dir.glob("*.safetensors") if p.name not in uploaded and mine(p))
        if not pending:
            done = (a.dir / "DONE").exists()
            if done or a.once:
                if a.shard == 0 and done:  # final metadata only once every shard's files are gone
                    while any(a.dir.glob("*.safetensors")):
                        time.sleep(a.interval)
                push_small(final=True)
                log.info("%s; %d files, %.1f GB uploaded and verified", "run DONE" if done else "one pass", len(uploaded), total_up / 1e9)
                return
            time.sleep(a.interval)
            continue
        t_batch = time.time()
        pend_gb = sum(p.stat().st_size for p in pending) / 1e9
        oldest = min(p.stat().st_mtime for p in pending)
        if not (a.dir / "DONE").exists() and pend_gb < a.min_batch_gb and time.time() - oldest < a.max_wait:
            time.sleep(min(a.interval, 30))  # let the batch grow: fewer commits (HF: 320/hour/repo)
            continue
        batch, size = [], 0
        for p in pending:
            batch.append(p)
            size += p.stat().st_size
            if size >= batch_bytes:
                break
        # hash in parallel: hashlib releases the GIL on large reads, so threads use several cores
        with ThreadPoolExecutor(max_workers=a.hash_workers) as ex:
            shas = list(ex.map(sha256, batch))
        local = {p.name: (h, p.stat().st_size) for p, h in zip(batch, shas)}
        for attempt in range(8):
            try:
                api.create_commit(a.repo, [CommitOperationAdd(f"{a.path_in_repo}/{p.name}", str(p)) for p in batch],
                                  repo_type="dataset", commit_message=f"{a.path_in_repo}: {len(batch)} files, {size / 1e9:.1f} GB")
                break
            except Exception as e:  # network / rate limit: back off and retry the same batch
                wait = min(a.retry_base * (attempt + 1), 6 * a.retry_base)
                log.warning("shard %d commit failed (%s), retry %d in %.0fs", a.shard, e, attempt + 1, wait)
                time.sleep(wait)
        else:
            raise SystemExit(f"shard {a.shard}: 8 failed commits in a row; stopping (local files kept)")
        infos = {i.path.rsplit("/", 1)[-1]: i for i in api.get_paths_info(
            a.repo, [f"{a.path_in_repo}/{p.name}" for p in batch], repo_type="dataset")}
        for p in batch:
            want_sha, want_size = local[p.name]
            info = infos.get(p.name)
            got = getattr(getattr(info, "lfs", None), "sha256", None) if info else None
            if got != want_sha or info.size != want_size:
                raise SystemExit(f"{p.name}: hub sha256/size {got}/{getattr(info, 'size', None)} != local {want_sha}/{want_size}; local file kept")
            rec = {"name": p.name, "bytes": want_size, "sha256": want_sha, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            with open(state_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            uploaded[p.name] = rec
            total_up += want_size
            if a.delete:
                os.remove(p)
        n_batches += 1
        if n_batches % a.meta_every == 0:
            push_small()
        dt = time.time() - t_batch
        log.info("shard %d/%d batch: %d files, %.1f GB verified in %.0fs (%.0f MB/s)%s | shard total %d files, %.1f GB", a.shard, a.nshards, len(batch), size / 1e9,
                 dt, size / 1e6 / max(dt, 1e-9), ", deleted locally" if a.delete else "", len(uploaded), total_up / 1e9)


if __name__ == "__main__":
    main()
