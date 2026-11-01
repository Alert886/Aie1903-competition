#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install --user 'uv>=0.6,<1'
UV=/root/.local/bin/uv
$UV python install 3.12
test -x .venv/bin/python || $UV venv --python 3.12 .venv
$UV pip install --python .venv/bin/python torch==2.11.0 --index-url https://pypi.org/simple
$UV pip install --python .venv/bin/python numpy==2.4.1 pandas==2.3.3 scipy scikit-learn chronos-forecasting==2.3.2 timesfm==3.0.2 transformers==5.19.0 pyarrow nbformat nbclient ipykernel matplotlib
$UV pip freeze --python .venv/bin/python > environment.lock.txt
