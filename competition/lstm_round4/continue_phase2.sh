#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903_lstm_round4_20261012
PY=/root/aie1903_lstm_20261012/.venv/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
while kill -0 11808 2>/dev/null && [ "$(ps -p 11808 -o stat= | cut -c1)" != Z ]; do sleep 2; done
if [ "$(ps -p 11780 -o args=)" = "bash run_iteration.sh" ]; then kill -KILL 11780; fi
"$PY" -c "import json; assert len(json.load(open('runs/main/screening.json')))==16; assert len(json.load(open('runs/main/extended.json')))==4"
"$PY" -m research search --out runs/phase2 --configs configs/phase2_matrix.json
"$PY" -m research stability --out runs/main --extra runs/phase2
"$PY" -c "import shutil; from pathlib import Path; src=Path('runs/phase2'); dst=Path('runs/main/phase2_evidence'); [( (dst/p.relative_to(src)).parent.mkdir(parents=True,exist_ok=True), shutil.copy2(p,dst/p.relative_to(src))) for p in src.rglob('*.json')]; shutil.copy2('phase2_amendment.json',dst/'amendment.json'); shutil.copy2('configs/phase2_matrix.json',dst/'matrix.json')"
"$PY" -m research freeze --out runs/main
"$PY" -m research verify --out runs/main
"$PY" -m research finalize --out runs/main
if [ -f runs/main/candidate_manifest.json ]; then "$PY" benchmark_members.py; fi
"$PY" make_outputs.py
echo ROUND4_COMPLETE
