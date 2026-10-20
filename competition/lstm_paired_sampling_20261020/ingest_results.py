"""Verify transferred result bytes and fill only missing local result files."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile


def main():
    archive = Path(sys.argv[1])
    expected = sys.argv[2]
    root = Path(__file__).resolve().parent
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected
    added = 0
    unchanged = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            rel = PurePosixPath(info.filename)
            assert not rel.is_absolute() and ".." not in rel.parts and rel.parts[0] == "runs"
            assert not any(part.startswith(".!!!") for part in rel.parts)
            assert not info.is_dir()
            path = root.joinpath(*rel.parts)
            data = z.read(info)
            if path.exists():
                assert path.read_bytes() == data, f"Existing local bytes differ: {rel}"
                unchanged += 1
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                added += 1
    report = dict(passed=True, archive_sha256=expected, files_added=added, identical_existing=unchanged)
    (root / "runs/download_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
