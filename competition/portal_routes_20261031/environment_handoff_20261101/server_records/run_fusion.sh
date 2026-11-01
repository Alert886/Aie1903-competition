#!/bin/bash
set -euo pipefail
for attempt in $(seq 1 360); do
 if grep -q RECOVERY_COMPLETE /root/aie1903/recovery.log; then break; fi
 if ! kill -0 920 2>/dev/null; then echo "Recovery stopped; fusion not started"; exit 1; fi
 sleep 10
done
grep -q RECOVERY_COMPLETE /root/aie1903/recovery.log
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/root/aie1903/.venv/bin/python
for TRACK in cell30 grid273; do
 export TRACK
 $PY -u generalization_round.py train --origins 1728
 $PY -u sequential_fusion.py
done
export TRACK=cell30
$PY -u generalization_round.py train --arms control larger --seeds 1903 2026
$PY -u stability_report.py
echo FUSION_STUDY_COMPLETE
