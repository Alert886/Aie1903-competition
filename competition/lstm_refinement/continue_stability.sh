#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903_lstm_refinement_20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
while kill -0 8404 2>/dev/null && [ "$(ps -p 8404 -o stat= | cut -c1)" != Z ]; do sleep 5; done
if ! grep -q '^SEARCH_COMPLETE$' iteration.log; then echo 'SEARCH_DID_NOT_COMPLETE'; exit 1; fi
/root/aie1903_lstm_20261012/.venv/bin/python -m research stability --out runs/main
echo STABILITY_COMPLETE
