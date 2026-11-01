#!/bin/bash
set -euo pipefail
for attempt in $(seq 1 360); do
 if grep -q CALENDAR_STUDY_COMPLETE /root/aie1903/calendar_study.log; then break; fi
 if ! kill -0 1221 2>/dev/null; then echo "Calendar worker failed; grid replication not started"; exit 1; fi
 sleep 10
done
grep -q CALENDAR_STUDY_COMPLETE /root/aie1903/calendar_study.log
cd /root/aie1903/portal_routes_20261031
export TRACK=grid273 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
/root/aie1903/.venv/bin/python -u generalization_round.py train --arms regularized_ema --seeds 1903 2026
/root/aie1903/.venv/bin/python -u stability_report.py
echo GRID_STABILITY_COMPLETE
