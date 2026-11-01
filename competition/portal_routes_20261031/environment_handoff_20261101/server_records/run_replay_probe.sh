#!/bin/bash
set -euo pipefail
for attempt in $(seq 1 360); do
 if grep -q LARGE_EXPERT_COMPLETE /root/aie1903/large_expert.log; then break; fi
 if ! kill -0 2668 2>/dev/null; then echo "Expert worker failed; probe not started"; exit 1; fi
 sleep 10
done
grep -q LARGE_EXPERT_COMPLETE /root/aie1903/large_expert.log
cd /root/aie1903/portal_routes_20261031
export TRACK=grid273 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
/root/aie1903/.venv/bin/python -u replay_probe.py
echo ALL_STAGES_COMPLETE
