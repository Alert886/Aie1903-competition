#!/bin/bash
set -euo pipefail
for attempt in $(seq 1 240); do
 if grep -q STUDY_COMPLETE /root/aie1903/generalization.log && grep -q FOUNDATION_DOWNLOAD_COMPLETE /root/aie1903/foundation_download.log; then break; fi
 if ! grep -q STUDY_COMPLETE /root/aie1903/generalization.log && ! kill -0 672 2>/dev/null; then echo "Study failed; recovery not started"; exit 1; fi
 if ! grep -q FOUNDATION_DOWNLOAD_COMPLETE /root/aie1903/foundation_download.log && ! kill -0 543 2>/dev/null; then echo "Download failed; recovery not started"; exit 1; fi
 sleep 10
done
grep -q STUDY_COMPLETE /root/aie1903/generalization.log
grep -q FOUNDATION_DOWNLOAD_COMPLETE /root/aie1903/foundation_download.log
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 AIE_MODELS=/root/aie1903/models
for TRACK in cell30 grid273; do
 export TRACK
 /root/aie1903/.venv/bin/python -u recover_reference.py
 /root/aie1903/.venv/bin/python -u online_recalibration.py --reference latest
done
echo RECOVERY_COMPLETE
