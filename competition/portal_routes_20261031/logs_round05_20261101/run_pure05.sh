set -euo pipefail
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for TRACK in cell30 grid273; do
 export TRACK
 /root/aie1903/.venv/bin/python -u round05_quantile_lstm.py
done
echo PURE05_COMPLETE
