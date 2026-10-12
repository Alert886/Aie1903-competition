#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Only the comparison environment needs these packages. Scratch code never imports them.
"$HOME/.local/bin/uv" pip install --python .venv/bin/python 'chronos-forecasting==2.3.2' 'timesfm==3.0.2' 'transformers==5.19.0' 'pyarrow>=18'
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download,model_info
from pathlib import Path
import json
Path('models').mkdir(exist_ok=True)
provenance={}
for repo,name,revision in [('amazon/chronos-2','chronos-2','29ec3766d36d6f73f0696f85560a422f50e8498c'),('google/timesfm-3.0-pytorch','timesfm-3','43046b85ec22d584a13f8098c2ed39c889e129c2')]:
    info=model_info(repo,revision=revision)
    provenance[name]={'repo':repo,'revision':info.sha}
    snapshot_download(repo,revision=info.sha,local_dir='models/'+name,allow_patterns=['*.json','*.safetensors','*.bin','*.pt','LICENSE','README.md'])
Path('models/downloads.json').write_text(json.dumps(provenance,indent=2))
PY
