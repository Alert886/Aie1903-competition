"""Hash the pure-LSTM deliverable; verify without ML dependencies."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['create','verify']);a=p.parse_args();path=ROOT/'delivery_manifest.json'
    if a.mode=='create':
        files={str(f.relative_to(ROOT)).replace('\\','/'):sha(f) for f in sorted(ROOT.rglob('*')) if f.is_file() and '__pycache__' not in f.parts and f!=path and not f.name.endswith(('.tar.gz','.zip','.pyc'))}
        path.write_text(json.dumps({'files':files,'credentials_saved':False},indent=2),encoding='utf-8');print(len(files),'hashed')
    else:
        files=json.loads(path.read_text(encoding='utf-8'))['files']
        for name,want in files.items():assert sha(ROOT/name)==want,name
        print(len(files),'verified')
if __name__=='__main__':main()
