"""Restore public foundation files at recorded revisions; verify every file hash."""
import argparse,hashlib,json
from pathlib import Path
from huggingface_hub import hf_hub_download

parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);args=parser.parse_args()
root=Path(args.root).resolve();manifest=json.loads((Path(__file__).parent/'foundation_models.json').read_text())
for model in manifest:
    directory=root/model['directory'];directory.mkdir(parents=True,exist_ok=True)
    for item in model['files']:
        path=directory/item['path']
        if not path.exists():
            hf_hub_download(model['repo'],item['path'],revision=model['revision'],local_dir=directory)
        assert path.stat().st_size==item['bytes'],path
        assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==item['sha256'],path
    print('Verified',model['repo'],model['revision'],flush=True)
(root/'models/sources.json').write_text(json.dumps([{k:m[k] for k in ['repo','name','revision']} for m in manifest if m['name']!='toto25b'],indent=2))
