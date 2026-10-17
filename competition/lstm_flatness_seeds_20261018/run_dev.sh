#!/usr/bin/env bash
set -euo pipefail
cd /ai/aiaiai/aie1903-next-20261013/lstm_flatness_seeds_20261018
PY=/ai/aiaiai/aie1903-next-20261013/.venv/bin/python
"$PY" -B seeds.py screen
"$PY" -B seeds.py audit --device cuda
"$PY" -B evaluate.py select
"$PY" -B audit_results.py
