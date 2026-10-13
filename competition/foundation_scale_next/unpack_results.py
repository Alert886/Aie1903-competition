"""Validate archive paths and every file hash before importing remote evidence."""
from pathlib import Path
import zipfile,json,hashlib
ROOT=Path(__file__).resolve().parent
with zipfile.ZipFile(ROOT/'results.zip') as z:
    manifest=json.loads(z.read('results_manifest.json'))
    assert set(z.namelist())==set(manifest)|{'results_manifest.json'}
    for name,digest in manifest.items():
        out=(ROOT/name).resolve();assert out.is_relative_to(ROOT.resolve())
        assert not any(x.startswith('.!!!') for x in Path(name).parts)
        raw=z.read(name);assert hashlib.sha256(raw).hexdigest()==digest
        if out.exists():assert hashlib.sha256(out.read_bytes()).hexdigest()==digest,('Existing file differs',name)
    for name in z.namelist():
        out=ROOT/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(z.read(name))
print('IMPORTED_VERIFIED',len(manifest))
