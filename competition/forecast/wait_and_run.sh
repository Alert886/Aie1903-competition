#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903
echo "WAIT_START $(date -Iseconds)"
while [[ ! -f /root/aie1903/INSTALL_OK ]]; do
  echo "WAITING_INSTALL $(date -Iseconds)"
  sleep 30
done
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^$/d' | wc -l)
  echo "GPU_USED_MIB=$used APPS=$apps $(date -Iseconds)"
  if [[ "$used" -lt 1500 && "$apps" -eq 0 ]]; then
    break
  fi
  sleep 60
done
echo "GPU_FREE $(date -Iseconds)"
source /root/aie1903/.venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONUNBUFFERED=1
python /root/aie1903/gpu_chronos.py
echo "GPU_SCRIPT_DONE $(date -Iseconds)"
