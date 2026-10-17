"""Restore remote evidence; never silently replace differing local files."""
from pathlib import Path
import zipfile,hashlib
ROOT=Path(__file__).resolve().parent
def main():
    count=0
    with zipfile.ZipFile(ROOT/'transfer_dev.zip') as z:
        for info in z.infolist():
            target=(ROOT/info.filename).resolve();assert target.is_relative_to(ROOT.resolve()) and not info.is_dir()
            content=z.read(info)
            if target.exists():assert target.read_bytes()==content,info.filename
            else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
            count+=1
    print('RESTORED_REMOTE_EVIDENCE',count)
if __name__=='__main__':main()
