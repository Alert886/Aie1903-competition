"""Check deliverable hashes without importing PyTorch."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['create','verify']);mode=a.parse_args().mode;path=ROOT/'delivery_manifest.json'
    if mode=='create':
        files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and p!=path and '__pycache__' not in p.parts and not p.name.endswith(('.tar.gz','.zip','.pyc'))}
        path.write_text(json.dumps({'files':files},indent=2),encoding='utf-8');print(len(files),'hashed')
    else:
        files=json.loads(path.read_text())['files']
        for name,want in files.items():assert sha(ROOT/name)==want,name
        print(len(files),'verified')
if __name__=='__main__':main()
