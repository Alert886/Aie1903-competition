"""Allowlisted result transfer; unknown entries are neither opened nor stat'ed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

ALLOWED = {".json", ".npy", ".pt", ".csv", ".log", ".md", ".ipynb", ".py", ".txt"}


def files(root):
    with os.scandir(root) as entries:
        for entry in sorted(entries, key=lambda x: x.name):
            if entry.name.startswith(".!!!") or entry.name in {"__pycache__", ".ipynb_checkpoints"}:
                continue
            if entry.is_dir(follow_symlinks=False):
                yield from files(Path(entry.path))
            elif Path(entry.name).suffix.lower() in ALLOWED and entry.is_file(follow_symlinks=False):
                yield Path(entry.path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    listed = list(files(root if args.full else root / "runs"))
    if args.metadata_only:
        listed = [p for p in listed if p.suffix.lower() not in {".pt", ".npy"}]
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in listed:
            z.write(path, path.relative_to(root).as_posix())
    print(json.dumps(dict(files=len(listed), uncompressed_bytes=sum(p.stat().st_size for p in listed),
                          archive_bytes=args.out.stat().st_size, archive_sha256=sha(args.out))))


if __name__ == "__main__":
    main()
