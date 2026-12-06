#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903_lstm_refinement_20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
while kill -0 8404 2>/dev/null && [ "$(ps -p 8404 -o stat= | cut -c1)" != Z ]; do sleep 5; done
if ! grep -q '^SEARCH_COMPLETE$' iteration.log; then echo 'SEARCH_DID_NOT_COMPLETE'; exit 1; fi
PY=/root/aie1903_lstm_20261012/.venv/bin/python
"$PY" -m research search --out runs/phase2 --configs configs/phase2_matrix.json
echo PHASE2_COMPLETE
"$PY" -m research stability --out runs/main --extra runs/phase2
echo STABILITY_COMPLETE
