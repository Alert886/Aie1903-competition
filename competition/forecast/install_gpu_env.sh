#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903
PY=/root/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12
if [[ ! -x .venv/bin/python ]]; then
  "$PY" -m venv .venv
fi
source .venv/bin/activate
python -m pip install -U pip
pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
pip install "chronos-forecasting>=2.0" pandas pyarrow
pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
python - <<'PY'
import torch
print("TORCH", torch.__version__, "CUDA", torch.cuda.is_available())
PY
touch /root/aie1903/INSTALL_OK
echo "INSTALL_OK $(date -Iseconds)"
