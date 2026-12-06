set -euo pipefail
cd /ai/aiaiai/aie1903-next-20261013/lstm_flatness_20261018
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 ../.venv/bin/python -B flatness.py screen
../.venv/bin/python -B evaluate.py select
