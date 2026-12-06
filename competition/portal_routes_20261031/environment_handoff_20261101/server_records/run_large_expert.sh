#!/bin/bash
set -euo pipefail
for attempt in $(seq 1 360); do
 if grep -q GRID_STABILITY_COMPLETE /root/aie1903/grid_stability.log; then break; fi
 if ! kill -0 1422 2>/dev/null; then echo "Grid stability failed; expert not started"; exit 1; fi
 sleep 10
done
grep -q GRID_STABILITY_COMPLETE /root/aie1903/grid_stability.log
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for TRACK in cell30 grid273; do
 export TRACK
 /root/aie1903/.venv/bin/python -u sequential_fusion.py --calendar
 /root/aie1903/.venv_toto/bin/python -u large_expert_round.py
done
echo LARGE_EXPERT_COMPLETE
