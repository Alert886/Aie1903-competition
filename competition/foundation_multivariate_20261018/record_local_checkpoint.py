"""Verify manually transferred official files and record the actual runtime."""
from pathlib import Path
import json, hashlib, importlib.metadata as m
root=Path(__file__).resolve().parent
a=json.loads((root/'checkpoint/download_receipt.json').read_text())
for name,expected in a['files'].items():
    assert hashlib.sha256((root/'checkpoint'/name).read_bytes()).hexdigest()==expected
a['versions']={n:m.version(n) for n in ['tirex-2','torch','numpy','pandas','flashrnn','mlstm-kernels','huggingface-hub','scipy']}
if (root/'source_receipt.json').exists():a['package_source']=json.loads((root/'source_receipt.json').read_text())
(root/'checkpoint_manifest.json').write_text(json.dumps(a,indent=2))
print('CHECKPOINT_VERIFIED',a['revision'],a['versions'],flush=True)
