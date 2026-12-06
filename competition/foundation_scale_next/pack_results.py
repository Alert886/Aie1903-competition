"""Export experiment evidence only, excluding environment, checkpoint and unrelated files."""
from pathlib import Path
import zipfile,hashlib,json
ROOT=Path(__file__).resolve().parent
allowed={'.py','.json','.npy','.csv','.log','.md','.png','.ipynb'}
files=[p for p in ROOT.rglob('*') if p.is_file() and p.suffix in allowed
       and not any(x in p.parts for x in ['.venv','checkpoint','__pycache__'])
       and not any(x.startswith('.!!!') for x in p.parts) and p.name!='results_manifest.json']
manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(ROOT/'results_manifest.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(ROOT/'results.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in files+[ROOT/'results_manifest.json']:z.write(p,p.relative_to(ROOT).as_posix())
print('PACKED',len(files),(ROOT/'results.zip').stat().st_size)
