#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903_chronos_lora_20261012/forecast/research_round4_20261012
export PYTHONPATH=/root/aie1903_chronos_lora_20261012/vendor
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
PY=/root/aie1903_lstm_20261012/.venv/bin/python
MODEL=/root/aie1903_lstm_20261012/models/chronos-2
OUT=lora_gpu_run2
echo "WAIT_GPU_FREE $(date -Iseconds)"
quiet=0
for attempt in $(seq 1 180); do
    gpu_jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d' | wc -l)
    if [[ "$gpu_jobs" -eq 0 ]]; then quiet=$((quiet+1)); else quiet=0; fi
    if [[ "$quiet" -ge 3 ]]; then break; fi
    sleep 10
done
if [[ "$quiet" -lt 3 ]]; then echo GPU_WAIT_TIMEOUT; exit 2; fi
echo "GPU_READY $(date -Iseconds)"
for stage in tune confirm audit; do
    "$PY" lora_trial.py --model-path "$MODEL" --out "$OUT" --stage "$stage" --run
    if ! "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["candidate"]["passes_gate"] else 3)' "$OUT/$stage.json"; then
        echo "STOP_GATE_FAILED $stage"
        echo LORA_TRIAL_COMPLETE
        exit 0
    fi
done
echo LORA_TRIAL_COMPLETE
