#!/bin/bash
set -euo pipefail
for attempt in $(seq 1 360); do
 if grep -q FUSION_STUDY_COMPLETE /root/aie1903/fusion_study.log; then break; fi
 if ! kill -0 1067 2>/dev/null; then echo "Fusion worker failed; calendar not started"; exit 1; fi
 sleep 10
done
grep -q FUSION_STUDY_COMPLETE /root/aie1903/fusion_study.log
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for TRACK in cell30 grid273; do
 export TRACK
 /root/aie1903/.venv/bin/python -u calendar_shrinkage.py --reference latest
 /root/aie1903/.venv/bin/python -u calendar_lstm_round.py
done
echo CALENDAR_STUDY_COMPLETE
