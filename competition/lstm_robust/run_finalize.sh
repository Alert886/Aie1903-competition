#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903_lstm_robust_20261012
while kill -0 16524 2>/dev/null && [ "$(ps -p 16524 -o stat= | cut -c1)" != Z ]; do sleep 2; done
test -f runs/steps/frozen.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
/root/aie1903_lstm_20261012/.venv/bin/python finalize.py
