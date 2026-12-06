#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORK_ROOT="${1:?Usage: bash restore_environments.sh /absolute/new/workspace}"
mkdir -p "$WORK_ROOT"
python3.12 -m venv "$WORK_ROOT/.venv"
"$WORK_ROOT/.venv/bin/python" -m pip install --no-deps -r "$SCRIPT_DIR/base.requirements.txt"
python3.12 -m venv "$WORK_ROOT/.venv_toto"
"$WORK_ROOT/.venv_toto/bin/python" -m pip install --no-deps -r "$SCRIPT_DIR/toto.requirements.txt"
BASE_SITE="$("$WORK_ROOT/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
TOTO_SITE="$("$WORK_ROOT/.venv_toto/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "$BASE_SITE" > "$TOTO_SITE/base_runtime.pth"
"$WORK_ROOT/.venv/bin/python" "$SCRIPT_DIR/smoke_check.py"
"$WORK_ROOT/.venv_toto/bin/python" "$SCRIPT_DIR/smoke_check.py" --toto
