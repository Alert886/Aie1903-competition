"""Create isolated Moirai environment, inheriting only existing supported runtime."""
from pathlib import Path
import subprocess
import sys
import tarfile
import json
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
ENV = PROJECT / '.venv-moirai'
UV = PROJECT / 'innovation_20261018/bootstrap/bin/uv'
BASE = PROJECT / '.venv'
source = json.loads((ROOT / 'source_lock.json').read_text())
package = ROOT / source['source_package_relative']
if not package.exists():
    with tarfile.open(ROOT / 'source' / ('uni2ts-' + source['code_revision'] + '.tar.gz')) as t:
        t.extractall(ROOT / 'vendor', filter='data')
if not ENV.exists():
    subprocess.run([str(UV), 'venv', str(ENV), '--python', str(BASE / 'bin/python')], check=True)
site = ENV / 'lib/python3.12/site-packages'
site.mkdir(parents=True, exist_ok=True)
(site / 'base_runtime.pth').write_text(str(BASE / 'lib/python3.12/site-packages') + '\n')
deps = ['lightning==2.6.1', 'pytorch-lightning==2.6.1', 'lightning-utilities==0.15.3',
        'torchmetrics==1.8.2', 'gluonts==0.14.4', 'einops==0.7.0',
        'jaxtyping==0.2.38', 'typeguard==2.13.3', 'toolz==1.0.0',
        'huggingface-hub==0.36.2', 'safetensors==0.7.0',
        'pydantic==2.12.5', 'pydantic-core==2.41.5', 'annotated-types==0.7.0',
        'typing-inspection==0.4.2', 'PyYAML==6.0.3', 'packaging==26.0',
        'tqdm==4.67.1', 'requests==2.32.5', 'charset_normalizer==3.4.4',
        'idna==3.11', 'urllib3==2.6.3', 'certifi==2026.2.25']
subprocess.run([str(UV), 'pip', 'install', '--python', str(ENV / 'bin/python'),
                '--no-deps', *deps, str(package)], check=True)
subprocess.run([str(ENV / 'bin/python'), '-c',
    'from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module; import torch; print("IMPORT_OK",torch.__version__)'], check=True)
