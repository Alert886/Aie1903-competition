set -e
cd /root/aie1903_round27
export OPENBLAS_NUM_THREADS=4
/root/aie1903_round17/.venv/bin/python -u portal_routes_20261031/round27_data.py > prepare.log 2>&1
/root/aie1903_round17/.venv/bin/python -u portal_routes_20261031/round27_gate.py > gates.log 2>&1
/root/aie1903_round17/.venv/bin/python -u portal_routes_20261031/round27_gpu_verify.py > gpu_verify.log 2>&1
/root/aie1903_round17/.venv/bin/python -u portal_routes_20261031/round27_report.py > report.log 2>&1
/root/aie1903_round17/.venv/bin/python -u portal_routes_20261031/round27_verify.py > verify.log 2>&1
