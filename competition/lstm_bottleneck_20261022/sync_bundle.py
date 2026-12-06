"""Explicit extension allowlist; excludes unknown names before any stat/open."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parent
ALLOWED={".py",".json",".md",".npy",".pt",".csv",".log",".ipynb",".txt"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files(directory):
    with os.scandir(directory) as entries:
        for entry in sorted(entries,key=lambda e:e.name):
            if entry.name.startswith(".") or entry.name in {"__pycache__","node_modules"}:
                continue
            if entry.is_dir(follow_symlinks=False):
                yield from files(Path(entry.path))
            elif Path(entry.name).suffix in ALLOWED and entry.is_file(follow_symlinks=False):
                yield Path(entry.path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--metadata-only",action="store_true")
    a=p.parse_args()
    selected=[f for f in files(ROOT) if not a.metadata_only or f.suffix not in {".npy",".pt"}]
    with zipfile.ZipFile(a.output,"w",zipfile.ZIP_DEFLATED) as z:
        for f in selected:
            z.write(f,f.relative_to(ROOT.parent).as_posix())
    print(json.dumps(dict(path=str(a.output),files=len(selected),sha256=sha(a.output),bytes=a.output.stat().st_size)))


if __name__=="__main__":
    main()
