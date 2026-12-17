#!/usr/bin/env bash
# V1 (frozen 2026-10-29_autinn_validation_v1_fresh_a.md) then V2 (..._v2_b_confirm.md) on the local _b1 store
set -uo pipefail
cd "$(dirname "$0")/../.."
export HF_HOME=$HOME/hf PATH=$HOME/.local/bin:$PATH PYTHONPATH=src
PY=.venv/bin/python; ST="--store-root results/store --store-tag resample_step-110_b1__win"
echo "[v1] start $(date -u +%T)"
$PY scripts/exp1_shift/jspace_shift.py all --rollouts results/resample_vllm/step-110_b1/rollouts.jsonl $ST --out data/jspace_shift/pass1_b1 --results results/jspace_shift/pass1_b1 --workers 12 || { echo "[v1] FAILED"; exit 1; }
echo "[v1] done $(date -u +%T)"
echo "[v2] trace start $(date -u +%T)"
$PY scripts/exp2_within/jspace_trace.py --out data/jspace_shift/pass1_b1 --results results/jspace_shift/trace_b1 --n-perm 1000 --seed 0 || echo "[v2] trace FAILED"
echo "[v2] trace done $(date -u +%T)"
for ARM in "prefill=" "prefill=I"; do
  echo "[v2] direction $ARM fetch $(date -u +%T)"
  $PY scripts/exp2_within/jspace_direction.py fetch --arm "$ARM" --pass1 data/jspace_shift/pass1_b1 --out data/jspace_shift/direction_b1 --results results/jspace_shift/direction_b1 $ST --workers 12 || { echo "[v2] direction fetch $ARM FAILED"; continue; }
  echo "[v2] direction $ARM analyze $(date -u +%T)"
  $PY scripts/exp2_within/jspace_direction.py analyze --arm "$ARM" --pass1 data/jspace_shift/pass1_b1 --out data/jspace_shift/direction_b1 --results results/jspace_shift/direction_b1 --clean strict --contrast attempted_vs_clean --folds 5 --n-perm 200 --n-random 50 --seed 0 || echo "[v2] direction analyze $ARM FAILED"
done
echo "[v1v2] ALL DONE $(date -u +%T)"
