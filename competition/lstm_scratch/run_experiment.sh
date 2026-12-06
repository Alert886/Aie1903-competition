#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
RUN=runs/main
REF=$RUN/reference
mkdir -p "$RUN"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export MPLBACKEND=Agg
"$PY" -m unittest discover -s tests -v
"$PY" -m lstm_lab --data-dir data backtest --out "$RUN/seasonal.json"
if [[ ! -f "$REF/manifest.json" ]]; then
  "$PY" -m lstm_lab --data-dir data external --out "$REF" --chronos-path models/chronos-2 --timesfm-path models/timesfm-3 --budget "$RUN/budget.json"
fi
"$PY" -m lstm_lab --data-dir data baselines --out "$RUN" --reference-dir "$REF"
if [[ ! -f "$RUN/extended.json" ]]; then
  "$PY" -m lstm_lab --data-dir data search --out "$RUN" --reference-dir "$REF"
fi
if [[ ! -f "$RUN/candidates.json" ]]; then
  "$PY" -m lstm_lab --data-dir data stability --out "$RUN" --reference-dir "$REF"
fi
if [[ ! -f "$RUN/frozen.json" ]]; then
  "$PY" -m lstm_lab --data-dir data freeze --out "$RUN" --reference-dir "$REF"
fi
"$PY" -m lstm_lab --data-dir data finalize --out "$RUN" --reference-dir "$REF"
"$PY" -m lstm_lab --data-dir data report --out "$RUN"
