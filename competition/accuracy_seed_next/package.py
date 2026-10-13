"""Package this completed round and verify every transferred file by SHA256."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
FOLDERS = ['accuracy_seed_next', 'fusion_regime_next']
ALLOWED = {'.py', '.json', '.npy', '.csv', '.md', '.txt', '.log', '.png', '.ipynb', '.yaml', '.yml'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack():
    files = sorted(p for folder in FOLDERS for p in (PARENT / folder).rglob('*')
                   if p.is_file() and p.suffix in ALLOWED
                   and p != ROOT / 'delivery_manifest.json'
                   and not any(part in ['.venv', 'checkpoint', '__pycache__'] or part.startswith('.!!!')
                               for part in p.parts))
    manifest = {
        'files': {p.relative_to(PARENT).as_posix(): digest(p) for p in files},
        'pure_delivery_manifest_sha256': digest(PARENT / 'lstm_shapelevel_next/delivery_manifest.json'),
        'pure_delivery': 'Separately verified directory on both hosts; includes scratch weights and matched controls.',
        'competition_submitted': False,
        'old_default_modified': False,
    }
    path = ROOT / 'delivery_manifest.json'
    path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    with zipfile.ZipFile(ROOT / 'seed_delivery.zip', 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for p in files + [path]:
            archive.write(p, p.relative_to(PARENT).as_posix())
    print('PACKED', len(files), 'bytes', (ROOT / 'seed_delivery.zip').stat().st_size)


def verify():
    manifest = json.loads((ROOT / 'delivery_manifest.json').read_text(encoding='utf-8'))
    for name, sha in manifest['files'].items():
        path = (PARENT / name).resolve()
        assert path.is_relative_to(PARENT.resolve()) and digest(path) == sha, name
    assert digest(PARENT / 'lstm_shapelevel_next/delivery_manifest.json') == manifest['pure_delivery_manifest_sha256']
    print('DELIVERY_VERIFIED', len(manifest['files']))


def install():
    with zipfile.ZipFile(ROOT / 'seed_delivery.zip') as archive:
        manifest_name = 'accuracy_seed_next/delivery_manifest.json'
        manifest = json.loads(archive.read(manifest_name))
        assert set(archive.namelist()) == set(manifest['files']) | {manifest_name}
        for name, sha in manifest['files'].items():
            path = (PARENT / name).resolve()
            assert path.is_relative_to(PARENT.resolve())
            assert not any(part.startswith('.!!!') for part in Path(name).parts)
            assert hashlib.sha256(archive.read(name)).hexdigest() == sha, name
        for name in archive.namelist():
            path = PARENT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
    verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['pack', 'verify', 'install'])
    args = parser.parse_args()
    globals()[args.command]()
