"""Transfer explicit allowed artifacts, leaving unknown files untouched."""
import argparse,tarfile
from pathlib import Path
from package import ROOT,allowed
p=argparse.ArgumentParser();p.add_argument('stage',choices=['source','dev','bridge','complete','metadata']);p.add_argument('--out',required=True);a=p.parse_args()
files=[x for x in ROOT.rglob('*') if x.is_file() and allowed(x)]
if a.stage=='source':files=[x for x in files if 'models' not in x.parts]
if a.stage=='dev':files=[x for x in files if 'frozen_dev' in x.parts or x.name in ['frozen.json','screening.json','registration.json','protocol.json']]
if a.stage=='bridge':files=[x for x in files if 'final' in x.parts or x.name in ['frozen.json','stability.json','dev_seed_metadata.json']]
if a.stage=='metadata':files=[x for x in files if x.suffix not in ['.pt','.npy']]
with tarfile.open(a.out,'w:gz',compresslevel=1) as t:
    for x in sorted(files):t.add(x,arcname=ROOT.name+'/'+str(x.relative_to(ROOT)).replace('\\','/'),recursive=False)
print(a.stage,len(files),'files',flush=True)
