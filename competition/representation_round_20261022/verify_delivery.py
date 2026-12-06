"""Read-only checksum verification of this research delivery; no training."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT/"delivery_manifest.json")
    args = parser.parse_args()
    record = json.loads(args.manifest.read_text(encoding="utf-8"))
    checked = 0
    for group in ["files", "baseline_dependencies"]:
        for name, item in record[group].items():
            rel = PurePosixPath(name)
            assert not rel.is_absolute() and ".." not in rel.parts and "\\" not in name and ":" not in name
            assert not any(part.startswith(".!!!") for part in rel.parts)
            path = (PROJECT/name).resolve()
            assert path.is_relative_to(PROJECT.resolve())
            assert path.stat().st_size == item["bytes"], name
            assert sha(path) == item["sha256"], name
            checked += 1
    print(f"PASS: {checked} research/baseline files match their frozen checksums.")
    print("No fitting, GPU, network, or competition submission was performed.")


if __name__ == "__main__":
    main()
