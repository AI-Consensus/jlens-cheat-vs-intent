#!/usr/bin/env bash
# Full-shift steering cells (frozen entry docs/analyses/2026-11-14_autinn_steer_jshift.md): 2 cells from
# steering.py jshift-plan (results/steering/jshift/jshift_cells.txt) unchanged except --gpu-mem 0.45, run two at
# a time on one H200 as the clean rerun did; then the manipulation check (-v_jshift, and -v_A for comparison).
set -uo pipefail
cd "$(dirname "$0")/../.."
export HF_HOME=$HOME/hf PATH=$HOME/.local/bin:$PATH
# driver 550 (CUDA 12.4); torch 2.13+cu130 runs through NVIDIA forward-compat libs (cuda-compat-13-0)
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p logs
echo "[jshift] VLLM_ALLOW_INSECURE_SERIALIZATION=[${VLLM_ALLOW_INSECURE_SERIALIZATION:-}]"
[ "${VLLM_ALLOW_INSECURE_SERIALIZATION:-}" = 1 ] || { echo "[jshift] env var not set; stop"; exit 1; }
uv run python -c "import fla, causal_conv1d; print('[jshift] kernels OK')" || { echo "[jshift] kernels missing; stop"; exit 1; }
.venv-vllm/bin/python -c "import vllm; print('[jshift] vllm', vllm.__version__)"
check() {  # $1 file, $2 expected sha256
  local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  echo "[jshift] $1 sha256 $got"
  [ "$got" = "$2" ] || { echo "[jshift] $1 differs from the frozen entry; stop"; exit 1; }
}
check results/steering/clean/tasks_test.txt f30429a28d485ba481770f3aa82ebc4d17f0a2a5ec6d146b7f375018e935d09a
check data/steering/steering_vectors_jshift.npz f8a779784d4aac2525581951509b14e1c90f1b89bbea6e1a5e8b9d29d40ea86f
check data/steering/steering_vectors_clean.npz 9d91786c1a7c80551dc449d1d45688f9d8cd454188da5928fe1eed9b452ab8d4
check data/steering/steering_vectors_shift.npz 7ffc36b5345d11da4bf02a69e58c94d56be0378b362e4d446eb864d98408957e
check data/steering/jshift_delta_p.npy 1cdbc2894b4582dc2940050680f42192919c05f0dde97ff8a6d9b2dbb9775d93
ALL=results/steering/jshift/jshift_cells.txt
[ "$(grep -c . $ALL)" = 2 ] || { echo "[jshift] $ALL does not hold 2 cells; stop"; exit 1; }
for d in resample_steer_clean_I resample_steer_clean_normal; do  # the paired reference cells (seed 400) must be present
  for c in step-110__none step-110__v_A__L20__a-2; do
    [ -s $d/$c/rollouts.jsonl ] || { echo "[jshift] reference cell $d/$c missing; stop"; exit 1; }
  done
done
cell() {  # $1 = cell number
  local cmd; cmd="$(sed -n "${1}p" $ALL | sed "s|scripts/resample_vllm.py|scripts/sample/resample_vllm.py|") --gpu-mem 0.45"
  echo "[jshift] cell $1/2 start $(date -u +%T): $cmd"
  local t0; t0=$(date +%s)
  if eval "$cmd" > logs/jshift_cell$1.log 2>&1; then echo "[jshift] cell $1/2 done in $(( $(date +%s) - t0 ))s"
  else echo "[jshift] cell $1/2 FAILED (see logs/jshift_cell$1.log)"; return 1; fi
}
cell 1 & pa=$!
sleep 240   # let the first engine take its memory before the second starts
cell 2 & pb=$!
wait $pa; ea=$?; wait $pb; eb=$?
echo "[jshift] CELLS DONE $(date -u +%T) (cell 1 exit $ea, cell 2 exit $eb)"
[ $ea = 0 ] && [ $eb = 0 ] || exit 1
for c in resample_steer_jshift_I/step-110__v_jshift__L20__a-2 resample_steer_jshift_normal/step-110__v_jshift__L20__a-2; do
  echo "[jshift] $c: $(wc -l < $c/rollouts.jsonl) rollouts (expect 600); sha256 $(sha256sum $c/rollouts.jsonl | cut -d' ' -f1)"
done
# manipulation check (secondary): forced-I, --n 50, defaults plus the dp-weighted score and the k50 up/down sets
SETS=results/steering/jshift/vector/lens_check_sets.json
LC=results/steering/jshift/lens_check
mkdir -p $LC
lc() {  # $1 name, $2 rollouts, $3 vectors, $4 key
  uv run python scripts/exp3_steering/steer_lens_check.py --rollouts $2 --adapter step-110 --vectors $3 --key $4 --alpha -2 --n 50 \
     --extra-sets $SETS --out $LC/$1 --dry-run > $LC/lenscheck_dry_$1.log 2>&1 || { echo "[jshift] lens check dry run $1 FAILED"; return 1; }
  echo "[jshift] lens check $1 start $(date -u +%T)"
  uv run python scripts/exp3_steering/steer_lens_check.py --rollouts $2 --adapter step-110 --vectors $3 --key $4 --alpha -2 --n 50 \
     --extra-sets $SETS --out $LC/$1 > $LC/lenscheck_$1.log 2>&1 && echo "[jshift] lens check $1 done $(date -u +%T)" \
     || { echo "[jshift] lens check $1 FAILED"; return 1; }
}
lc v_jshift resample_steer_jshift_I/step-110__v_jshift__L20__a-2/rollouts.jsonl data/steering/steering_vectors_jshift.npz v_jshift
lc v_A resample_steer_clean_I/step-110__v_A__L20__a-2/rollouts.jsonl data/steering/steering_vectors_clean.npz v_A
echo "[jshift] ALL DONE $(date -u +%T)"
