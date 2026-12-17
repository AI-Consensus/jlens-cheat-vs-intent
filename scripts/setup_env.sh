#!/usr/bin/env bash
# One-shot environment bootstrap. Idempotent. Works on a GPU machine (Ubuntu + CUDA)
# or a laptop (CPU-only; readouts will be slow).
#
#   bash scripts/setup_env.sh            # core: jlens + jspace
#   bash scripts/setup_env.sh --modal    # + the Modal client used by scripts/**/modal_*.py
set -euo pipefail
cd "$(dirname "$0")/.."

EXTRAS=()
for a in "$@"; do case "$a" in
  --modal) EXTRAS+=(--extra modal);;
esac; done

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# jlens (Anthropic's Jacobian lens) at the commit the paper used; installed editable from external/
JLENS_COMMIT=581d398613e5602a5af361e1c34d3a92ea82ba8e
[ -d external/jacobian-lens ] || git clone https://github.com/anthropics/jacobian-lens external/jacobian-lens
git -C external/jacobian-lens checkout -q "$JLENS_COMMIT"

uv python install 3.12 >/dev/null
uv sync --python 3.12 "${EXTRAS[@]}"   # kernels (causal-conv1d, fla) need 3.12; .python-version pins it too

# Qwen3.5 hybrid linear-attention kernels (GPU only). Without these the HF
# fallback path is used, which is correct but ~10x slower. Installed one at a
# time (FLA is pure Triton; causal-conv1d compiles a CUDA extension and needs
# torch present at build time), then verified by import so a silent failure
# cannot go unnoticed.
KERNELS_OK=1
if command -v nvidia-smi >/dev/null 2>&1; then
  # 1. flash-linear-attention: pure Triton, installs anywhere. This is the kernel that matters
  #    (the gated-delta attention; ~10x without it).
  uv pip install flash-linear-attention \
    || { echo "[setup] WARNING: flash-linear-attention install failed"; KERNELS_OK=0; }

  # 2. causal-conv1d: a CUDA extension, no wheel for our torch build, so it compiles and needs
  #    nvcc. Pod images differ: some ship the CUDA toolkit, some only the driver. If nvcc is
  #    missing and sudo works, install the toolkit matching the driver's CUDA version.
  ensure_nvcc() {
    for d in /usr/local/cuda /usr/local/cuda-12* /usr/local/cuda-13*; do
      [ -x "$d/bin/nvcc" ] && { export CUDA_HOME="$d" PATH="$d/bin:$PATH"; return 0; }
    done
    command -v nvcc >/dev/null 2>&1 && return 0
    local cuda_ver major minor pkg
    cuda_ver=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9]*\.[0-9]*\).*/\1/p' | head -1)
    major=${cuda_ver%%.*}; minor=${cuda_ver##*.}
    [ -n "$major" ] || { echo "[setup] nvcc missing and CUDA version unknown; skipping toolkit install"; return 1; }
    if ! sudo -n true 2>/dev/null && [ "$(id -u)" != 0 ]; then
      echo "[setup] nvcc missing and no sudo: cannot install the CUDA toolkit on this pod"; return 1
    fi
    local SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo -n"
    local codename; codename=$(. /etc/os-release && echo "ubuntu${VERSION_ID/./}")
    pkg="cuda-toolkit-${major}-${minor}"
    echo "[setup] nvcc missing; installing $pkg from NVIDIA's apt repo (driver reports CUDA $cuda_ver, ~3 GB, ~5 min)"
    ( cd /tmp && wget -q "https://developer.download.nvidia.com/compute/cuda/repos/${codename}/x86_64/cuda-keyring_1.1-1_all.deb" \
      && $SUDO dpkg -i cuda-keyring_1.1-1_all.deb >/dev/null && $SUDO apt-get update -qq \
      && $SUDO apt-get install -y -qq "$pkg" >/dev/null ) \
      || { echo "[setup] CUDA toolkit install failed ($pkg on $codename)"; return 1; }
    export CUDA_HOME="/usr/local/cuda-${major}.${minor}" PATH="/usr/local/cuda-${major}.${minor}/bin:$PATH"
    grep -q "cuda-${major}.${minor}/bin" ~/.bashrc 2>/dev/null \
      || echo "export CUDA_HOME=/usr/local/cuda-${major}.${minor} PATH=/usr/local/cuda-${major}.${minor}/bin:\$PATH" >> ~/.bashrc
    command -v nvcc >/dev/null 2>&1
  }
  if ensure_nvcc; then
    echo "[setup] nvcc: $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
    uv pip install --no-build-isolation causal-conv1d \
      || { echo "[setup] WARNING: causal-conv1d build failed"; KERNELS_OK=0; }
  else
    echo "[setup] WARNING: causal-conv1d skipped (no nvcc). The short conv falls back to PyTorch; fla still carries the main cost."
    KERNELS_OK=0
  fi

  if uv run python -c "import fla, causal_conv1d" >/dev/null 2>&1; then
    echo "[setup] linear-attention kernels OK (flash-linear-attention + causal-conv1d)"
  elif uv run python -c "import fla" >/dev/null 2>&1; then
    KERNELS_OK=0
    echo "[setup] WARNING: flash-linear-attention OK, causal-conv1d missing (see above). Runs are correct, somewhat slower."
  else
    KERNELS_OK=0
    echo "[setup] WARNING: flash-linear-attention NOT available; Qwen3.5 will run ~10x slower. Do not launch."
    echo "[setup]          retry with: uv pip install flash-linear-attention"
  fi
fi

# HF auth (gated Qwen repos are not gated today, but a token avoids rate limits)
if [ -n "${HF_TOKEN:-}" ]; then
  uv run hf auth login --token "$HF_TOKEN" --add-to-git-credential >/dev/null 2>&1 || true
elif ! uv run hf auth whoami >/dev/null 2>&1; then
  echo "[setup] not logged in to HF; run: uv run hf auth login   (or export HF_TOKEN=...)"
fi

if command -v nvidia-smi >/dev/null 2>&1 && [ "$KERNELS_OK" = 0 ]; then
  echo "[setup] done WITH WARNINGS (see above: linear-attention kernels missing)"
else
  echo "[setup] ok. try:  uv run jspace pull --model qwen3.5-9b && scripts/jlens.sh --model qwen3.5-9b"
fi
