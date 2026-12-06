#!/bin/bash
set -euo pipefail
for attempt in $(seq 1 180); do
  if test -f /root/aie1903/environment.lock.txt; then break; fi
  if ! kill -0 259 2>/dev/null; then exit 1; fi
  sleep 10
done
test -f /root/aie1903/environment.lock.txt
cd /root/aie1903/portal_routes_20261031
export AIE_MODELS=/root/aie1903/models HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60
/root/aie1903/.venv/bin/python -u foundation_base.py download
echo FOUNDATION_DOWNLOAD_COMPLETE
