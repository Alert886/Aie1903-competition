import hashlib,json,tarfile
from pathlib import Path
root=Path(__file__).resolve().parent;base=root.parent
archive=base/'grid273_r8_budget_research_20261109.tar.gz'
v=json.loads((root/'FULL_ARCHIVE_VERIFICATION.json').read_text())
with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==v['sha256']
manifest=json.loads((root/'FULL_ARCHIVE_MANIFEST.json').read_text());count=0
with tarfile.open(archive,'r|gz') as t:
    for member in t:
        assert member.isfile();target=(base/member.name).resolve();assert target.is_relative_to(root.resolve())
        rel=str(target.relative_to(root)).replace('\\','/');target.parent.mkdir(parents=True,exist_ok=True)
        h=hashlib.sha256()
        with t.extractfile(member) as stream,target.open('wb') as dest:
            while chunk:=stream.read(1024*1024):dest.write(chunk);h.update(chunk)
        if rel!='FULL_ARCHIVE_MANIFEST.json':
            e=manifest[rel];assert target.stat().st_size==e['bytes'] and h.hexdigest()==e['sha256'];count+=1
assert count==len(manifest)==v['verified_members']
(root/'LOCAL_ARCHIVE_VERIFICATION.json').write_text(json.dumps(dict(passed=True,sha256=v['sha256'],verified_members=count),indent=2)+'\n')
print('LOCAL_ARCHIVE_ALL_HASHES_VERIFIED',count)
