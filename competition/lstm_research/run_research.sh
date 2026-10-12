#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export AIE1903_BASE_PROJECT=/root/aie1903_lstm_20261012
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export MPLBACKEND=Agg
PY="$AIE1903_BASE_PROJECT/.venv/bin/python"
RUN=runs/main
# v1 is finishing its original development-only seed/ablation work on this GPU.
while [[ ! -f "$AIE1903_BASE_PROJECT/runs/main/candidates.json" ]]; do
  if ! kill -0 5333 2>/dev/null; then
    echo 'V1 development stage stopped before producing candidates; inspect stability.log.' >&2
    exit 1
  fi
  sleep 10
done
test ! -f "$AIE1903_BASE_PROJECT/runs/main/audit.json"
"$PY" -m unittest discover -s tests -v
if [[ ! -f runs/verification/throughput.json ]]; then
  "$PY" -m research profile --out runs/verification
fi
"$PY" -m research smoke --out runs/verification/smoke
"$PY" -m research register --out "$RUN"
if [[ ! -f "$RUN/extended.json" ]]; then "$PY" -m research search --out "$RUN"; fi
if [[ ! -f "$RUN/candidates.json" ]]; then "$PY" -m research stability --out "$RUN"; fi
if [[ ! -f "$RUN/frozen.json" ]]; then "$PY" -m research freeze --out "$RUN"; fi
"$PY" -m research finalize --out "$RUN"
"$PY" -m research report --out "$RUN"
