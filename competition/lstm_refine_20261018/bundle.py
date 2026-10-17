"""Explicit-allowlist transfer/package helper; unknown files remain untouched."""
import argparse, hashlib, json, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ALLOWED={'.py','.json','.csv','.npy','.npz','.pt','.ipynb','.md','.log','.txt','.sh'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def package(output,manifest=False):
    files=[p for p in ROOT.rglob('*') if p.is_file() and p.suffix in ALLOWED
      and not any(q.startswith('.!!!') or q=='__pycache__' for q in p.relative_to(ROOT).parts)
      and p.name!='delivery_manifest.json']
    entries={p.relative_to(ROOT).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(files)}
    if manifest:
        dst=ROOT/'delivery_manifest.json';dst.write_text(json.dumps(entries,indent=2,ensure_ascii=False),encoding='utf-8');files.append(dst)
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in files:z.write(p,p.relative_to(ROOT).as_posix())
    print(json.dumps({'files':len(files),'bytes':Path(output).stat().st_size,'sha256':sha(Path(output))}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('--manifest',action='store_true');a=p.parse_args();package(a.output,a.manifest)
