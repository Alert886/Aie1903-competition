set -euo pipefail
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 AIE_MODELS=/root/aie1903/models
for TRACK in cell30 grid273; do
 export TRACK
 /root/aie1903/.venv/bin/python -u round05_foundation.py
done
echo HYBRID05_COMPLETE
