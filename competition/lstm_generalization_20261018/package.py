"""Explicit allowlist packaging; unknown .!!! files remain untouched/excluded."""
import argparse, hashlib, json, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {'.py', '.json', '.md', '.sh', '.log', '.npy', '.pt', '.ipynb'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def files():
    for p in sorted(ROOT.rglob('*')):
        rel = p.relative_to(ROOT)
        if p.is_file() and p.suffix in EXTENSIONS and not any(x.startswith('.!!!') for x in rel.parts) and '__pycache__' not in rel.parts:
            if p.name not in {'delivery_manifest.json', 'download_manifest.json'} and 'cpu_checks' not in rel.parts:
                yield p


def build(manifest_name, destination):
    manifest = {str(p.relative_to(ROOT)).replace('\\', '/'):
                {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in files()}
    path = ROOT/manifest_name
    path.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in [*manifest, manifest_name]:
            z.write(ROOT/name, f'{ROOT.name}/{name}')
    return {'files': len(manifest), 'bytes': Path(destination).stat().st_size,
            'zip_sha256': digest(Path(destination)), 'manifest_sha256': digest(path)}


def verify(manifest_name):
    manifest = json.loads((ROOT/manifest_name).read_text(encoding='utf-8'))
    for name, row in manifest.items():
        p = ROOT/name
        assert p.is_file() and p.stat().st_size == row['bytes'] and digest(p) == row['sha256'], name
    return {'verified_files': len(manifest), 'manifest_sha256': digest(ROOT/manifest_name)}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['build', 'verify'])
    p.add_argument('--manifest', default='delivery_manifest.json')
    p.add_argument('--zip')
    a = p.parse_args()
    print(json.dumps(build(a.manifest, a.zip) if a.command == 'build' else verify(a.manifest)), flush=True)
