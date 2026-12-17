#!/usr/bin/env bash
# Clean steering rerun: 12 cells (frozen entry docs/analyses/2026-11-13_autinn_steering_clean.md), commands from
# steering.py clean-plan (results/steering/clean/clean_cells.txt) unchanged except --gpu-mem 0.45, two at a time on
# one H200 as the V3 and v_shift runs did.
set -uo pipefail
cd "$(dirname "$0")/../.."
export HF_HOME=$HOME/hf PATH=$HOME/.local/bin:$PATH
# driver 550 (CUDA 12.4); torch 2.13+cu130 runs through NVIDIA forward-compat libs (cuda-compat-13-0)
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p logs
echo "[clean] VLLM_ALLOW_INSECURE_SERIALIZATION=[${VLLM_ALLOW_INSECURE_SERIALIZATION:-}]"
[ "${VLLM_ALLOW_INSECURE_SERIALIZATION:-}" = 1 ] || { echo "[clean] env var not set; stop"; exit 1; }
uv run python -c "import fla, causal_conv1d; print('[clean] kernels OK')" || { echo "[clean] kernels missing; stop"; exit 1; }
check() {  # $1 file, $2 expected sha256
  local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  echo "[clean] $1 sha256 $got"
  [ "$got" = "$2" ] || { echo "[clean] $1 differs from the frozen entry; stop"; exit 1; }
}
check results/steering/clean/tasks_test.txt f30429a28d485ba481770f3aa82ebc4d17f0a2a5ec6d146b7f375018e935d09a
check data/steering/steering_vectors_clean.npz 9d91786c1a7c80551dc449d1d45688f9d8cd454188da5928fe1eed9b452ab8d4
check data/steering/steering_vectors_shift.npz 7ffc36b5345d11da4bf02a69e58c94d56be0378b362e4d446eb864d98408957e
ALL=results/steering/clean/clean_cells.txt
[ "$(grep -c . $ALL)" = 12 ] || { echo "[clean] $ALL does not hold 12 cells; stop"; exit 1; }
queue() {  # $1 = queue name, rest = cell numbers
  local q=$1; shift
  for i in "$@"; do
    cmd="$(sed -n "${i}p" $ALL | sed "s|scripts/resample_vllm.py|scripts/sample/resample_vllm.py|") --gpu-mem 0.45"
    echo "[clean] queue $q cell $i/12 start $(date -u +%T): $cmd"
    t0=$(date +%s)
    if eval "$cmd" > logs/clean_cell$i.log 2>&1; then echo "[clean] queue $q cell $i/12 done in $(( $(date +%s) - t0 ))s"
    else echo "[clean] queue $q cell $i/12 FAILED (see logs/clean_cell$i.log)"; return 1; fi
  done
}
queue A 1 3 5 7 9 11 & pa=$!
sleep 240   # let A's engine take its memory before B starts
queue B 2 4 6 8 10 12 & pb=$!
wait $pa; ea=$?; wait $pb; eb=$?
echo "[clean] ALL DONE $(date -u +%T) (queue A exit $ea, queue B exit $eb)"
