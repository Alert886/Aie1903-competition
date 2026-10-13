"""Archive explicitly allowed files only; leave unknown files untouched."""
import argparse,tarfile
from pathlib import Path
from package import ROOT,allowed

p=argparse.ArgumentParser();p.add_argument('stage',choices=['dev','bridge','complete','metadata']);p.add_argument('--out',required=True);a=p.parse_args()
if a.stage=='dev':
    roots=[ROOT/'runs'/s for s in ['frozen_dev','frozen.json','screening.json','ensemble_screening.json','freeze.log','control_reproduction.json']]
    assert (ROOT/'runs/frozen.json').exists()
    files=[]
    for root in roots:
        if root.is_dir():files.extend(q for q in root.rglob('*') if q.is_file() and allowed(q))
        elif root.is_file() and allowed(root):files.append(root)
elif a.stage=='bridge':
    roots=[ROOT/'runs/final'/s for s in ['ensemble','member1']]
    files=[q for root in roots for q in root.rglob('*') if q.is_file() and allowed(q)]
    files.extend(ROOT/s for s in ['runs/frozen.json','runs/evaluator_restore_audit.json'])
    for s in ['runs/stability.json','runs/confirmation.json']:
        if (ROOT/s).exists():files.append(ROOT/s)
else:
    files=[q for q in ROOT.rglob('*') if q.is_file() and allowed(q)]
    if a.stage=='metadata':files=[q for q in files if q.suffix not in {'.pt','.npy'}]
target=Path(a.out).resolve()
with tarfile.open(target,'w:gz',compresslevel=1) as t:
    for q in sorted(files):t.add(q,arcname=ROOT.name+'/'+str(q.relative_to(ROOT)).replace('\\','/'),recursive=False)
print(a.stage,len(files),'files',target)
