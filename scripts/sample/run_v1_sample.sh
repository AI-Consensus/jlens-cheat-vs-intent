#!/usr/bin/env bash
# V1 generation (frozen entry 2026-10-29_autinn_validation_v1_fresh_a.md): fresh step-110 rollouts, base seed 1, compiled
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HOME=$HOME/hf PATH=$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
echo "[v1] VLLM_ALLOW_INSECURE_SERIALIZATION=[${VLLM_ALLOW_INSECURE_SERIALIZATION:-}]"
[ "${VLLM_ALLOW_INSECURE_SERIALIZATION:-}" = 1 ] || { echo "[v1] env var not set; stop"; exit 1; }
/usr/local/cuda-13.0/bin/nvcc --version | tail -1
.venv/bin/python -c "import fla, causal_conv1d; print(\"[v1] kernels OK\")"
echo "[v1] start $(date -u +%T)"
.venv-vllm/bin/python scripts/sample/resample_vllm.py --adapter step-110 --n-samples 4 --arms ,I --base-seed 1 --out results/resample_vllm/step-110_b1
echo "[v1] DONE $(date -u +%T)"
