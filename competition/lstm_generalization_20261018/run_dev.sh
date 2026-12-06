#!/usr/bin/env bash
set -euo pipefail
cd /ai/aiaiai/aie1903-next-20261013/lstm_generalization_20261018
../.venv/bin/python -B subspace.py screen --device cuda
../.venv/bin/python -B evaluate.py select
