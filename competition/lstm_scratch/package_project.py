"""Build a source/data bundle without secrets, virtual environments, weights or run outputs."""
from pathlib import Path
import tarfile
import hashlib
import json

root=Path(__file__).resolve().parent
destination=root/'runs'/'deployment.tar.gz'
destination.parent.mkdir(exist_ok=True)
files=[]
for p in root.rglob('*'):
    if not p.is_file() or any(x in p.relative_to(root).parts for x in ['runs','.venv','__pycache__','.ipynb_checkpoints']): continue
    if p.suffix in ['.py','.md','.json','.sh','.txt','.ipynb'] or p.name=='.gitignore': files.append((p,str(p.relative_to(root))))
for name in ['cell_217_train.csv','cell_217_test.csv']:
    files.append((root.parent/'forecast'/'data'/name,'data/'+name))
with tarfile.open(destination,'w:gz') as t:
    for p,name in sorted(files,key=lambda x:x[1]): t.add(p,arcname=name,recursive=False)
print(destination)
print('FILES',len(files),'BYTES',destination.stat().st_size,'SHA256',hashlib.sha256(destination.read_bytes()).hexdigest())
