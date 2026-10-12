#!/bin/bash
set -euo pipefail
cd /root/aie1903
PY=/root/aie1903/.venv/bin/python
DATA=/root/aie1903/data
OUT=/root/aie1903/research_round2_20260924/aligned_cache_run1
CHRONOS=/root/.cache/huggingface/hub/models--amazon--chronos-2/snapshots/29ec3766d36d6f73f0696f85560a422f50e8498c
TIMESFM=/root/aie1903/models/timesfm-3
run() {
  echo "BEGIN $*"
  "$PY" -u research_round2_20260924/aligned_gpu.py --data-dir "$DATA" --output-dir "$OUT" "$@"
  echo "END $*"
}
run --model timesfm --mode base --model-path "$TIMESFM" --origins 288
run --model chronos --mode base --model-path "$CHRONOS" --origins 576
run --model timesfm --mode base --model-path "$TIMESFM" --origins 576
run --model timesfm --mode symmetric --model-path "$TIMESFM" --origins 576
run --model timesfm --mode grouped --model-path "$TIMESFM" --origins 576
run --model chronos --mode cross --model-path "$CHRONOS" --origins 576
echo ALL_STAGE_AB_DONE
