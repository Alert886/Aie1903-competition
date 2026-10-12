#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903_lstm_refinement_20261012
PY=/root/aie1903_lstm_20261012/.venv/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
while kill -0 8294 2>/dev/null && [ "$(ps -p 8294 -o stat= | cut -c1)" != Z ]; do sleep 2; done
if ! grep -q '^OK$' tests.log; then echo 'TESTS_DID_NOT_PASS'; exit 1; fi
"$PY" gpu_smoke.py
"$PY" -m research search --out runs/main
echo SEARCH_COMPLETE
