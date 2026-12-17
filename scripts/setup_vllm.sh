#!/usr/bin/env bash
# vLLM in its own venv (.venv-vllm): vLLM pins its own torch, which must not replace the project's
# torch 2.11 in .venv. scripts/sample/resample_vllm.py runs with this venv's python; it imports jspace from
# src/ directly, so only jspace's light dependencies are added here.
#
#   bash scripts/setup_vllm.sh            # latest vLLM
#   VLLM_VERSION=0.x.y bash scripts/setup_vllm.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
SPEC="vllm${VLLM_VERSION:+==$VLLM_VERSION}"
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python "$SPEC" datasets pyyaml
.venv-vllm/bin/python - <<'EOF'
import torch, transformers, vllm
print(f"[setup_vllm] vllm {vllm.__version__}, torch {torch.__version__} (CUDA {torch.version.cuda}), "
      f"transformers {transformers.__version__}, GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
cfg = transformers.AutoConfig.from_pretrained("Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a")
print(f"[setup_vllm] transformers reads Qwen3.5: {type(cfg).__name__}")
EOF
echo "[setup_vllm] OK -> .venv-vllm/bin/python scripts/sample/resample_vllm.py ..."
