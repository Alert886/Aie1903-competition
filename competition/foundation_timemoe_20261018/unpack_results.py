"""Read transport safely, never overwrite different frozen bytes."""
from pathlib import Path
import zipfile,hashlib
ROOT=Path(__file__).resolve().parent
def main():
    with zipfile.ZipFile(ROOT/'transfer_results.zip') as z:
        for item in z.infolist():
            if any(x.startswith('.!!!') for x in Path(item.filename).parts):continue
            p=(ROOT/item.filename).resolve();assert p.is_relative_to(ROOT.resolve()) and not item.is_dir();b=z.read(item)
            if p.exists():assert hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256(b).digest(),str(p)
            else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
    print('UNPACK_OK',flush=True)
if __name__=='__main__':main()
