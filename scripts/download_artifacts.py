"""Download and verify the private Release assets; requires an authorized gh login."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def restore(archive, catalog):
    if digest(archive) != catalog['asset']['sha256']:
        raise ValueError('Release ZIP checksum mismatch')
    expected = catalog['files']
    with zipfile.ZipFile(archive) as package:
        names = package.namelist()
        if len(names) != len(set(names)) or set(names) != set(expected) | {'ARTIFACTS_MANIFEST.json'}:
            raise ValueError('Unexpected archive entries')
        if json.loads(package.read('ARTIFACTS_MANIFEST.json')) != expected:
            raise ValueError('Artifact manifest mismatch')
        # Validate every entry and existing target before writing anything.
        for name, metadata in expected.items():
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name or path.parts[0] != 'competition':
                raise ValueError('Unsafe archive path')
            target = ROOT.joinpath(*path.parts)
            if not target.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError('Archive target escapes the repository')
            with package.open(name) as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != metadata['sha256'] or package.getinfo(name).file_size != metadata['bytes']:
                raise ValueError(f'Corrupt artifact: {name}')
            if target.exists() and digest(target) != actual:
                raise FileExistsError(f'Existing local file differs; move it aside first: {name}')
        restored = 0
        for name in expected:
            target = ROOT / name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    with package.open(name) as source:
                        shutil.copyfileobj(source, stream)
                except BaseException:
                    stream.close()
                    temp.unlink(missing_ok=True)
                    raise
            temp.replace(target)
            restored += 1
    print(f'Verified {len(expected)} artifacts; restored {restored} files.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, action='append', help='Use downloaded ZIPs; repeat for each selected bundle')
    parser.add_argument('--profile', choices=['latest','history'], default='latest', help='latest: compact prediction package; history: every experiment artifact')
    args = parser.parse_args()
    catalog = json.loads((ROOT / 'competition/artifacts.json').read_text(encoding='utf-8'))
    bundles=catalog.get('bundles',[catalog])
    bundles=[b for b in bundles if args.profile=='history' or b.get('profile','latest')=='latest']
    if args.archive:
        supplied={p.name:p for p in args.archive}
        missing=[b['asset']['name'] for b in bundles if b['asset']['name'] not in supplied]
        if missing:parser.error('Missing selected archives: '+', '.join(missing))
        for bundle in bundles:restore(supplied[bundle['asset']['name']],bundle)
        return
    if not shutil.which('gh'):
        parser.error('Install GitHub CLI and run gh auth login, or use --archive with the downloaded ZIP.')
    with tempfile.TemporaryDirectory(prefix='aie1903-release-') as folder:
        for bundle in bundles:
            subprocess.run(['gh', 'release', 'download', bundle['tag'], '--repo', bundle['repository'],
                            '--pattern', bundle['asset']['name'], '--dir', folder], check=True)
            restore(Path(folder) / bundle['asset']['name'], bundle)


if __name__ == '__main__':
    main()
