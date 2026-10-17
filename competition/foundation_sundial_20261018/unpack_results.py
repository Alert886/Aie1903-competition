"""Safe transport unpack: existing different bytes are never overwritten."""
from pathlib import Path
import argparse,hashlib,zipfile
ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('kind',choices=['small','samples']);a=ap.parse_args()
    with zipfile.ZipFile(ROOT/f'transfer_{a.kind}.zip') as z:
        for item in z.infolist():
            if any(x.startswith('.!!!') for x in Path(item.filename).parts):continue
            dest=(ROOT/item.filename).resolve();assert dest.is_relative_to(ROOT.resolve()) and not item.is_dir()
            content=z.read(item)
            if dest.exists():assert hashlib.sha256(dest.read_bytes()).digest()==hashlib.sha256(content).digest(),str(dest)
            else:dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(content)
    print('UNPACK_OK',a.kind,flush=True)
if __name__=='__main__':main()
