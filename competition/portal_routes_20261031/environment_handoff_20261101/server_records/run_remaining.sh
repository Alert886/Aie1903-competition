#!/bin/bash
set -euo pipefail
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/root/aie1903/.venv/bin/python
for TRACK in cell30 grid273; do
 export TRACK
 $PY -u calendar_shrinkage.py --reference latest
 $PY -u calendar_lstm_round.py
 $PY -u sequential_fusion.py --calendar
done
export TRACK=grid273
$PY -u generalization_round.py train --arms regularized_ema --seeds 1903 2026
$PY -u stability_report.py
$PY -u replay_probe.py
for TRACK in cell30 grid273; do
 export TRACK
 /root/aie1903/.venv_toto/bin/python -u large_expert_round.py
done
echo ALL_STAGES_COMPLETE
