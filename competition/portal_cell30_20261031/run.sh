#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=.venv/bin/python
$PY external.py download > download.log 2>&1 &
DOWNLOAD_PID=$!
$PY experiment.py verify
$PY experiment.py screen
wait "$DOWNLOAD_PID"
$PY external.py run
$PY experiment.py freeze
$PY experiment.py finalize
echo EXPERIMENT_FINISHED
