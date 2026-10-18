set -euo pipefail
cd /ai/aiaiai/aie1903-next-20261013/lstm_lowrank_20261018
PY=/ai/aiaiai/aie1903-next-20261013/.venv/bin/python
"$PY" -B runner.py screen
"$PY" -B runner.py audit --device cuda
"$PY" -B evaluate.py select
