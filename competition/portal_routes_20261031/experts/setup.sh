#!/usr/bin/env bash
set -euo pipefail
cd /root/aie1903_routes_20261031
UV=/root/.local/bin/uv
BASE=/root/aie1903_cell30_20261031/.venv/lib/python3.12/site-packages
for name in legacy modern moirai tempo; do
  test -x experts/env_$name/bin/python || $UV venv --python .venv/bin/python experts/env_$name
  echo "$BASE" > experts/env_$name/lib/python3.12/site-packages/base_runtime.pth
done
$UV pip install --python experts/env_legacy/bin/python --no-deps 'transformers==4.40.1' 'huggingface-hub==0.24.7' 'tokenizers==0.19.1'
$UV pip install --python experts/env_modern/bin/python --no-deps toto-2==2.0.0 tirex-2==0.3.1 granite-tsfm==0.3.10 tfc-t0==0.6.0 rotary-embedding-torch==0.8.9 einops==0.8.1 dd-unit-scaling gluonts==0.14.4 jaxtyping==0.2.38 typeguard==2.13.3 toolz tabicl lightgbm statsmodels peft hydra-core omegaconf antlr4-python3-runtime==4.9.3 flashrnn mlstm-kernels jsonargparse
$UV pip install --python experts/env_moirai/bin/python --no-deps lightning==2.6.1 pytorch-lightning==2.6.1 lightning-utilities==0.15.3 torchmetrics==1.8.2 gluonts==0.14.4 einops==0.7.0 jaxtyping==0.2.38 typeguard==2.13.3 toolz huggingface-hub==0.36.2 pydantic==2.12.5 pydantic-core==2.41.5 annotated-types==0.7.0 typing-inspection==0.4.2
$UV pip install --python experts/env_tempo/bin/python --no-deps einops==0.8.1 flash-linear-attention==0.5.2 fla-core==0.5.2 omegaconf hydra-core antlr4-python3-runtime==4.9.3
for name in legacy modern moirai tempo; do
  $UV pip install --python experts/env_$name/bin/python --no-deps requests urllib3 charset-normalizer certifi
done
test -x experts/env_granite/bin/python || $UV venv --python .venv/bin/python experts/env_granite
printf '%s\n%s\n' /root/aie1903_routes_20261031/experts/env_modern/lib/python3.12/site-packages "$BASE" > experts/env_granite/lib/python3.12/site-packages/base_runtime.pth
$UV pip install --python experts/env_granite/bin/python --no-deps transformers==4.57.6 huggingface-hub==0.36.0 tokenizers==0.22.2 datasets==4.2.0 dill multiprocess xxhash
for name in legacy modern moirai tempo; do
  $UV pip freeze --python experts/env_$name/bin/python > experts/env_$name.lock.txt
done
