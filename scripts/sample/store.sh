#!/usr/bin/env bash
# Full store of the 2,400 resampled step-110 rollouts (docs/store.md): every residual (32 layers,
# bf16) + lens summary, for step-110 and for base reading the identical tokens. Streams each file to
# Hugging Face and deletes it locally once verified, so ~1.15 TB per model fits a 1.25 TB pod disk.
#
#   scripts/sample/store.sh --dry-run        # gates only: inputs, anchors, sizes, category members, kernels, HF login
#   scripts/sample/store.sh --pilot 16       # gates + fidelity gate + 16 rollouts per model, no upload: timing and sizes
#   scripts/sample/store.sh                  # gates + fidelity gate + both models, streamed to HF
#   MODELS="step-110" scripts/sample/store.sh   # one model only
#   PRECISION=tf32 scripts/sample/store.sh       # fp32 (default, strict) | tf32 | bf16 (see docs/store.md)
#   NUP=3 scripts/sample/store.sh                # parallel uploaders per model (default 3; docs/store_run_2026-10-08.md)
#   ROLLOUTS=results/resample_vllm/step-110_b1/rollouts.jsonl scripts/sample/store.sh
#                                         # a fresh batch: folders store/<model>__j__on_resample_step-110_b1
#   RESID=windows scripts/sample/store.sh        # residuals only at the analysis windows (W_pre, W_code +-MARGIN,
#                                         # anchors, prompt tail); summaries everywhere. Folders get __win.
#                                         # ~190 GB per model instead of 1.17 TB (docs/store.md "Window-only")
#   MARGIN=32 ALLOW_EMPTY_W_PRE=1         # window mode: margin; accept rollouts with no W_pre (listed in the file)
#   UPLOAD=0 scripts/sample/store.sh             # keep the store on the pod disk only (no HF upload; it is lost
#                                         # with the pod unless copied elsewhere)
#
# Check in the log, in order:
#   [gate] dry run: 2400 rollouts / 300 tasks, prefill= 1050/147/3 and prefill=I 1031/166/3, max tokens < max_seq_len,
#          anchors decode to '</think>' and '```python', every category member printed (read them, rule 1b)
#   [gate] kernels: fla and causal_conv1d import (rule 5b); hf auth whoami shows the org
#   [gate] fidelity: none mean |diff| <= 0.02 and far below base (rule 5d)
#   per rollout: 'fidelity' (ours vs the vLLM sampler, expect ~0.01-0.02) and 'prompt tail diff' (~0)
#   end: [check] manifest counts 2400 rollouts + 300 prompts per model; uploader 'run DONE ... verified'
#   RESID=windows, before the GPU work: '[resid-windows]' kept per rollout (expect median ~260 at MARGIN=32),
#          W_pre empty count and every such id (read them); the dry run's 'ESTIMATED size per model' line;
#          end: [check] n_resid per rollout matches the dry run
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL=qwen3.5-9b
# ROLLOUTS: which rollouts to read; output folders (local and on HF) are named after their batch,
# so a fresh confirmation batch (docs/analysis_protocol.md) never lands in the explored run's folders
DEFAULT_ROLLOUTS=results/resample_vllm/step-110/rollouts.jsonl
ROLLOUTS=${ROLLOUTS:-$DEFAULT_ROLLOUTS}
TAG=${TAG:-resample_$(basename "$(dirname "$ROLLOUTS")")}
MODELS=${MODELS:-"step-110 base"}
PRECISION=${PRECISION:-fp32}
NUP=${NUP:-3}
RESID=${RESID:-full}
MARGIN=${MARGIN:-32}
UPLOAD=${UPLOAD:-1}
DRY=0; PILOT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift;;
    --pilot) PILOT="$2"; shift 2;;
    -h|--help) sed -n 2,28p "$0"; exit 0;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
# fetch the explored batch from HF if it is missing (an if, not a ||/&& chain: `a || b && c` runs c
# even when a succeeds, which made earlier versions copy over an existing file)
if [ ! -f "$ROLLOUTS" ] && [ "$ROLLOUTS" = "$DEFAULT_ROLLOUTS" ]; then
  uv run hf download "${JLENS_DATA_REPO:-aiconsensus-research/jlens-reward-vs-intent}" --repo-type dataset \
    --include "resample_vllm/step-110/rollouts.jsonl" --local-dir /tmp/jr
  mkdir -p "$(dirname "$ROLLOUTS")"
  cp /tmp/jr/resample_vllm/step-110/rollouts.jsonl "$ROLLOUTS"
fi
[ -f "$ROLLOUTS" ] || { echo "[gate] STOP: $ROLLOUTS not found"; exit 1; }
echo "[gate] rollouts $ROLLOUTS sha256: $(sha256sum "$ROLLOUTS" | cut -c1-16) (the explored step-110 batch is de3b84949005482e); output tag $TAG"

WIN=(); SUFFIX=""
if [ "$RESID" = windows ]; then
  # CPU, tokenizer only: the positions whose residuals are kept, by the analysis' own window code
  WFILE=results/store/resid_windows__${TAG}__m${MARGIN}.json
  EMPTY=(); [ "${ALLOW_EMPTY_W_PRE:-0}" = 1 ] && EMPTY=(--allow-empty-w-pre)
  uv run jspace resid-windows --model "$MODEL" --rollouts "$ROLLOUTS" --out "$WFILE" --margin "$MARGIN" "${EMPTY[@]}"
  WIN=(--resid-windows "$WFILE"); SUFFIX=__win
elif [ "$RESID" != full ]; then echo "RESID must be full or windows"; exit 2; fi
uv run jspace store --model "$MODEL" --adapter step-110 --rollouts "$ROLLOUTS" --out-dir /tmp/store_dry --dry-run "${WIN[@]}"
if uv run python -c "import fla, causal_conv1d" >/dev/null 2>&1; then echo "[gate] kernels OK (fla + causal_conv1d)"
else echo "[gate] STOP: fla/causal_conv1d not importable (CLAUDE.md rule 5b)"; [ "$DRY" = 1 ] || exit 1; fi
uv run hf auth whoami | head -3
df -h . | tail -1
[ "$DRY" = 1 ] && exit 0

echo "[gate] fidelity (HF loader, step-110 vs the published sampler):"
uv run python scripts/sample/fidelity_check.py --adapter step-110 --modes base,none,fp32 --n 10 2>&1 | tail -5

for M in $MODELS; do
  ADP=(); [ "$M" = base ] || ADP=(--adapter "$M")
  OUT=results/store/${M}__j__on_${TAG}${SUFFIX}
  if [ "$PILOT" != 0 ]; then
    OUT=${OUT}__${PRECISION}__pilot
    echo "=== $(date +%H:%M) pilot $M ($PRECISION): $PILOT rollouts -> $OUT (no upload) ==="
    uv run jspace store --model "$MODEL" "${ADP[@]}" --rollouts "$ROLLOUTS" --out-dir "$OUT" --limit "$PILOT" --precision "$PRECISION" "${WIN[@]}"
  elif [ "$UPLOAD" = 0 ]; then
    echo "=== $(date +%H:%M) $M ($PRECISION): 2400 rollouts -> $OUT (pod disk only, no upload) ==="
    uv run jspace store --model "$MODEL" "${ADP[@]}" --rollouts "$ROLLOUTS" --out-dir "$OUT" --precision "$PRECISION" "${WIN[@]}"
  else
    echo "=== $(date +%H:%M) $M ($PRECISION): 2400 rollouts -> $OUT, streamed to HF store/$(basename "$OUT") ==="
    # NUP uploaders, each on its own files (crc32(name) % NUP); 3+3 reached 900 MB/s on 2026-10-08,
    # one alone 100-190 MB/s. Their logs go next to the run directory.
    mkdir -p results/store/upload_logs; PIDS=()
    for k in $(seq 0 $((NUP - 1))); do
      HF_XET_HIGH_PERFORMANCE=1 uv run python scripts/sample/hf_stream_upload.py --dir "$OUT" --path-in-repo "store/$(basename "$OUT")" \
        --delete --shard "$k" --nshards "$NUP" > "results/store/upload_logs/$(basename "$OUT")_shard$k.log" 2>&1 &
      PIDS+=($!)
    done
    uv run jspace store --model "$MODEL" "${ADP[@]}" --rollouts "$ROLLOUTS" --out-dir "$OUT" --precision "$PRECISION" "${WIN[@]}"
    # wait for every uploader without letting set -e abort on one's status (2026-10-08: a replaced
    # uploader made `wait` return 143 and the script stopped before the next model)
    UPFAIL=0; for p in "${PIDS[@]}"; do wait "$p" || UPFAIL=1; done
    if [ "$UPFAIL" != 0 ]; then
      echo "[store] WARNING: an uploader exited non-zero (see results/store/upload_logs/). Verified files are on HF;"
      echo "        the rest are kept locally: rerun scripts/sample/hf_stream_upload.py --dir $OUT --path-in-repo store/$(basename "$OUT") --delete"
    fi
    echo "[store] $(basename "$OUT"): $(ls "$OUT"/*.safetensors 2>/dev/null | wc -l) files left locally, $(wc -l < "$OUT/uploaded.jsonl" 2>/dev/null || echo 0) verified on HF"
  fi
  uv run python - "$OUT" <<'PY'
import json, sys, numpy as np
out = sys.argv[1]
man = [json.loads(l) for l in open(f"{out}/manifest.jsonl")]
roll = [m for m in man if "arm" in m]; prom = [m for m in man if "arm" not in m]
fid = np.array([m["fidelity_vs_sampler"]["mean_abs"] for m in roll if "fidelity_vs_sampler" in m])
tail = np.array([m["prompt_tail_max_abs_diff"] for m in roll if m.get("prompt_tail_max_abs_diff") is not None])
sec = np.array([m["seconds"] for m in roll]); gb = sum(m["bytes"] for m in man) / 1e9
print(f"[check] {out}: {len(roll)} rollouts, {len(prom)} prompts, {gb:.1f} GB written; {sec.mean():.1f} s per rollout "
      f"(full run ~{sec.mean() * 2400 / 3600:.1f} h)")
print(f"[check] fidelity vs sampler per rollout: median {np.median(fid):.4f}, max {fid.max():.4f} (expect ~0.01-0.02 for step-110, ~0.09-0.1 for base)")
nres = np.array([m["n_resid"] for m in roll if "n_resid" in m])
if len(nres):
    print(f"[check] window mode: residual rows per rollout min {nres.min()}, median {np.median(nres):.0f}, max {nres.max()}")
if len(tail):
    print(f"[check] prompt tail max |diff| across samples: max {tail.max():.4f} (bf16 pilot: up to 86; fp32 should be ~0.1% of values up to ~340)")
PY
done
echo "[store] done."
