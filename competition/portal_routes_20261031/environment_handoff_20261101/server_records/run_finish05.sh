set -euo pipefail
while kill -0 4950 2>/dev/null; do sleep 5; done
grep -q PURE05_COMPLETE /root/aie1903/pure05.log
grep -q HYBRID05_COMPLETE /root/aie1903/hybrid05.log
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for TRACK in cell30 grid273; do
 export TRACK
 /root/aie1903/.venv/bin/python -u round05_diagnostics.py
 /root/aie1903/.venv/bin/python -u round05_fusion.py
 /root/aie1903/.venv/bin/python -u round05_export.py
done
echo ROUND05_COMPLETE
