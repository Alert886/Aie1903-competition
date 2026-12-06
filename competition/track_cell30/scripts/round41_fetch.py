"""Restore exact archived Chronos/TimesFM weights; verify archived digests."""
from pathlib import Path
import json,hashlib,concurrent.futures
from round34_fetch import download
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'round41_cell30_sunday_holdout_20261103'

def fetch(m):
    for file in m['files']:
        path=OUT/'models'/m['name']/file['path']
        download(f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{file['path']}",path)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==file['sha256']
    print('VERIFIED_MODEL',m['name'],flush=True)

if __name__=='__main__':
    sources=json.loads((ROOT/'environment_handoff_20261101/foundation_models.json').read_text())[:2]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as p:
        for f in [p.submit(fetch,m) for m in sources]:f.result()
