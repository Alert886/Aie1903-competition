#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Isolated environment; never changes the system Python or driver.
python3 -m pip install --user 'uv>=0.6,<1'
UV="$HOME/.local/bin/uv"
"$UV" python install 3.12
"$UV" venv --python 3.12 .venv
"$UV" pip install --python .venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
"$UV" pip install --python .venv/bin/python 'numpy>=2,<3' 'pandas>=2.2,<4' 'matplotlib>=3.8,<4' 'nbformat>=5,<6' 'nbclient>=0.10,<1' 'ipykernel>=6,<8'
.venv/bin/python -m pip freeze > environment.lock.txt || "$UV" pip freeze --python .venv/bin/python > environment.lock.txt
.venv/bin/python -c 'import torch; x=torch.randn(2,12,1,device="cuda"); m=torch.nn.LSTM(1,16,batch_first=True).cuda(); m(x)[0].square().mean().backward(); print(torch.__version__,torch.cuda.get_device_name(),"LSTM_FORWARD_BACKWARD_OK")'
