#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903_lstm_refinement_20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
while kill -0 8940 2>/dev/null && [ "$(ps -p 8940 -o stat= | cut -c1)" != Z ]; do sleep 5; done
if ! grep -q '^STABILITY_COMPLETE$' phase2.log; then echo 'STABILITY_DID_NOT_COMPLETE'; exit 1; fi
PY=/root/aie1903_lstm_20261012/.venv/bin/python
"$PY" -m unittest discover -s tests -v > tests_final.log 2>&1
"$PY" - <<'PY'
from pathlib import Path
import shutil
source=Path('runs/phase2'); target=Path('runs/main/phase2_evidence')
for p in source.rglob('*.json'):
 d=target/p.relative_to(source); d.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,d)
shutil.copy2('phase2_amendment.json',target/'adaptive_registration.json')
PY
"$PY" -m research freeze --out runs/main
"$PY" -m research finalize --out runs/main
"$PY" -m research verify --out runs/main
"$PY" make_outputs.py
cp /root/aie1903_lstm_20261012/runs/main/budget.json runs/verification/budget_at_completion.json
"$PY" package_delivery.py
echo REFINEMENT_COMPLETE
