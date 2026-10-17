"""Result-only transport ZIP: excludes pretrained assets, opaque files and helpers."""
from pathlib import Path
import hashlib,zipfile,json
ROOT=Path(__file__).resolve().parent
def main():
    paths=sorted(p for p in (ROOT/'runs').rglob('*') if p.is_file() and not any(x.startswith('.!!!') for x in p.relative_to(ROOT).parts))
    paths += [p for p in ROOT.glob('environment*.json')]
    out=ROOT/'transfer_results.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for p in paths:z.write(p,p.relative_to(ROOT).as_posix())
    print(json.dumps(dict(files=len(paths),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest())),flush=True)
if __name__=='__main__':main()
