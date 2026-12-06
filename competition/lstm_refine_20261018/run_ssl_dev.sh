#!/usr/bin/env bash
set -euo pipefail
cd /ai/aiaiai/aie1903-next-20261013/lstm_refine_20261018
PY=../.venv/bin/python
$PY -B -c 'import evaluate_ssl as e; e.validate()'
$PY -B reconstruction.py verify --device cuda
$PY -B reconstruction.py screen
$PY -B evaluate_ssl.py freeze
$PY -B evaluate_ssl.py dev_seeds
