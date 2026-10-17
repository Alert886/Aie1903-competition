"""Check installed official package bytes against locked local source; CPU only."""
from pathlib import Path
import importlib.metadata as md
import uni2ts
from moirai_run import ROOT,read,write,sha
lock=read(ROOT/'source_lock.json')
source=ROOT/lock['source_package_relative']/'src/uni2ts'
installed=Path(uni2ts.__file__).resolve().parent
rows=[]
for path in sorted(source.rglob('*.py')):
    rel=path.relative_to(source)
    assert not any(x.startswith('.!!!') for x in rel.parts)
    target=installed/rel
    assert target.is_file() and sha(path)==sha(target),str(rel)
    rows.append(dict(path=rel.as_posix(),sha256=sha(path)))
write(ROOT/'installed_source_audit.json',dict(passed=True,code_revision=lock['code_revision'],
    files=rows,package_version=md.version('uni2ts'),installed_source_modified=False,
    torch=md.version('torch'),numpy=md.version('numpy'),GPU_used=False))
print('INSTALLED_SOURCE_EXACT',len(rows))
