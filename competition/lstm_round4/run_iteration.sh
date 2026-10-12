#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903_lstm_round4_20261012
PY=/root/aie1903_lstm_20261012/.venv/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$PY" -m unittest discover -s tests -v > tests.log 2>&1
"$PY" gpu_smoke.py
"$PY" -m research search --out runs/main
"$PY" -m research stability --out runs/main
"$PY" -m research freeze --out runs/main
"$PY" -m research verify --out runs/main
"$PY" -m research finalize --out runs/main
if [ -f runs/main/candidate_manifest.json ]; then "$PY" benchmark_members.py; fi
"$PY" make_outputs.py
echo ROUND4_COMPLETE
