#!/bin/bash
set -euo pipefail
cd /root/aie1903/portal_routes_20261031
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for attempt in $(seq 1 180); do
  if test -f /root/aie1903/environment.lock.txt; then break; fi
  if ! kill -0 259 2>/dev/null; then echo "Environment setup stopped before lock was written"; exit 1; fi
  sleep 10
done
test -f /root/aie1903/environment.lock.txt
PY=/root/aie1903/.venv/bin/python
for TRACK in cell30 grid273; do
  export TRACK
  $PY generalization_round.py verify
done
for TRACK in cell30 grid273; do
  export TRACK
  $PY generalization_round.py train
  $PY generalization_round.py analyze
done
echo STUDY_COMPLETE
