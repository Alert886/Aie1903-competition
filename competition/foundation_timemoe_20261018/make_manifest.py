"""Shareable source/evidence only. Pretrained weights and transport helpers excluded."""
from pathlib import Path
import hashlib,json,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    forbidden={'checkpoint','wheels','vendor','bootstrap','__pycache__','.venv'};allowed={'.py','.json','.md','.txt','.log','.csv','.npy','.npz','.ipynb','.yaml','.yml','.toml'}
    records=[]
    for p in sorted(ROOT.rglob('*')):
        rel=p.relative_to(ROOT)
        if not p.is_file() or any(x in forbidden or x.startswith('.!!!') for x in rel.parts) or p.name in ['remote_session.py','delivery_manifest.json'] or p.suffix.lower() not in allowed:continue
        records.append(dict(path=rel.as_posix(),sha256=sha(p),bytes=p.stat().st_size,storage='release_history' if p.suffix in {'.npy','.npz'} else 'git'))
    frozen=json.loads((ROOT/'runs/frozen.json').read_text())
    d=dict(schema=1,status='complete_empty_DEV_freeze' if not frozen['selected'] else 'completed_frozen_experiment',files=records,count=len(records),protocol_sha256=sha(ROOT/'protocol.json'),source_registration_sha256=sha(ROOT/'source_registration.json'),frozen_sha256=sha(ROOT/'runs/frozen.json'),exclusions=sorted(forbidden)+['remote_session.py','transfer_*.zip','any .!!! path'],historical_windows_previously_exposed=True,independent_blind_validation=False)
    out=ROOT/'delivery_manifest.json';out.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print('MANIFEST',len(records),sha(out),flush=True)
if __name__=='__main__':main()
