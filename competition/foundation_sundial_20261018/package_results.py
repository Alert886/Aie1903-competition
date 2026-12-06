"""Transport only this experiment's result files; pretrained assets stay excluded."""
from pathlib import Path
import argparse, hashlib, json, zipfile
ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('kind',choices=['small','samples']);a=ap.parse_args()
    paths=sorted(p for p in (ROOT/'runs').rglob('*') if p.is_file() and not any(x.startswith('.!!!') for x in p.relative_to(ROOT).parts) and ('samples' in p.relative_to(ROOT).parts)==(a.kind=='samples'))
    if a.kind=='small':
        paths += [ROOT/n for n in ['environment_runtime.json','environment_analysis.json','bootstrap_receipt.json'] if (ROOT/n).exists()]
    output=ROOT/f'transfer_{a.kind}.zip'
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for p in paths:z.write(p,p.relative_to(ROOT).as_posix())
    h=hashlib.sha256()
    with output.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    print(json.dumps(dict(kind=a.kind,files=len(paths),bytes=output.stat().st_size,sha256=h.hexdigest())),flush=True)
if __name__=='__main__':main()
