"""Allowlisted delivery; regenerate large CPU panel tensors from raw data."""
import argparse, hashlib, json, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
EXTENSIONS={'.py','.json','.md','.sh','.log','.npy','.pt','.ipynb','.csv','.txt'}


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def files():
    for p in sorted(ROOT.rglob('*')):
        rel=p.relative_to(ROOT)
        if not p.is_file() or p.suffix not in EXTENSIONS or '__pycache__' in rel.parts or any(x.startswith('.!!!') for x in rel.parts):continue
        if p.name in {'delivery_manifest.json','download_manifest.json'}:continue
        if 'banks' in rel.parts and p.suffix=='.pt':continue
        yield p


def build(manifest_name,destination):
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):{'bytes':p.stat().st_size,'sha256':digest(p)} for p in files()}
    path=ROOT/manifest_name;path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as z:
        for name in [*manifest,manifest_name]:z.write(ROOT/name,f'{ROOT.name}/{name}')
    return {'files':len(manifest),'bytes':Path(destination).stat().st_size,'zip_sha256':digest(Path(destination)),
        'manifest_sha256':digest(path),'excluded':'Rebuildable runs/banks/panel*.pt, __pycache__, unknown .!!! files'}


def verify(manifest_name):
    manifest=json.loads((ROOT/manifest_name).read_text(encoding='utf-8'))
    for name,row in manifest.items():
        p=ROOT/name;assert p.is_file() and p.stat().st_size==row['bytes'] and digest(p)==row['sha256'],name
    return {'verified_files':len(manifest),'manifest_sha256':digest(ROOT/manifest_name)}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['build','verify']);p.add_argument('--manifest',default='delivery_manifest.json');p.add_argument('--zip');args=p.parse_args()
    print(json.dumps(build(args.manifest,args.zip) if args.command=='build' else verify(args.manifest)),flush=True)
