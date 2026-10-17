"""Hash only shareable experiment artifacts; exclude weights and opaque local files."""
from pathlib import Path
import hashlib,json,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def main():
    excluded={'checkpoint','wheels','vendor','bootstrap','__pycache__','.venv'}
    allowed={'.py','.json','.md','.txt','.log','.csv','.npy','.npz','.ipynb','.yaml','.yml','.toml','.lock'}
    paths=[]
    for p in sorted(ROOT.rglob('*')):
        rel=p.relative_to(ROOT)
        if not p.is_file() or any(x in excluded or x.startswith('.!!!') for x in rel.parts) or p.suffix.lower() not in allowed or p.name=='delivery_manifest.json':continue
        paths.append(p)
    records=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p),storage='release_history' if p.suffix in {'.npy','.npz'} else 'git') for p in paths]
    result=dict(schema=1,status='complete_empty_DEV_freeze',default_changed=False,files=records,count=len(records),
        protocol_sha256=sha(ROOT/'protocol.json'),source_registration_sha256=sha(ROOT/'source_registration.json'),frozen_sha256=sha(ROOT/'runs/frozen.json'),
        exclusions=['checkpoint/','wheels/','vendor/','bootstrap/','__pycache__/','.venv/','transfer_*.zip','any .!!! path'],
        disclosure='Repeatedly exposed historical development windows; no new CONF/final/CSV. No pretrained weights shared.')
    out=ROOT/'delivery_manifest.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('MANIFEST',len(records),sha(out),flush=True)
if __name__=='__main__':main()
