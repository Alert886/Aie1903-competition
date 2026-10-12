#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903_lstm_robust_20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/root/aie1903_lstm_20261012/.venv/bin/python
"$PY" verify.py
"$PY" step_experiment.py screen
"$PY" step_experiment.py stability
echo TRAIN_AND_FREEZE_COMPLETE
