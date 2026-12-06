set -e
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for track in cell30 grid273; do
 TRACK=$track /root/aie1903/.venv/bin/python -u round06_basis_lstm.py
done
echo PURE06_COMPLETE
