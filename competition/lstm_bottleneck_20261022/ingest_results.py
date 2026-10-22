"""Verify a download and fill missing local files without overwriting changes."""
import argparse
import json
from pathlib import Path
import zipfile
from sync_bundle import ALLOWED,sha

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("--sha256",required=True)
    args=p.parse_args()
    assert sha(args.archive)==args.sha256
    count=0
    with zipfile.ZipFile(args.archive) as z:
        for info in z.infolist():
            parts=Path(info.filename).parts
            assert parts[0]==ROOT.name and not any(x==".." or x.startswith(".") for x in parts)
            assert Path(info.filename).suffix in ALLOWED
            destination=ROOT.parent/Path(info.filename)
            raw=z.read(info)
            if destination.exists():
                assert destination.read_bytes()==raw, f"Existing file differs: {info.filename}"
            else:
                destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes(raw)
            count+=1
    report=dict(passed=True,archive_sha256=args.sha256,verified_files=count,
                existing_files_never_overwritten=True,source="registered remote experiment")
    (ROOT/"runs/download_verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
