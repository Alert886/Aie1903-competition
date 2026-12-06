set -e
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 AIE_MODELS=/root/aie1903/models
for track in cell30 grid273; do
 TRACK=$track /root/aie1903/.venv/bin/python -u round06_calibration.py
done
echo CALIBRATION06_COMPLETE
