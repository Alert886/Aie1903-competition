import argparse,hashlib,json,tarfile
from pathlib import Path
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root
    files=[p for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc',) and p.name not in ('FULL_ARCHIVE_MANIFEST.json','FULL_ARCHIVE_VERIFICATION.json')]
    manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
    m=root/'FULL_ARCHIVE_MANIFEST.json';m.write_text(json.dumps(manifest,indent=2)+'\n')
    archive=root.parent/'grid273_r8_budget_research_20261109.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=3) as t:
        for p in files+[m]:t.add(p,arcname=str(Path(root.name)/p.relative_to(root)),recursive=False)
    count=0
    with tarfile.open(archive,'r|gz') as t:
        for member in t:
            rel=str(Path(member.name).relative_to(root.name));assert member.isfile()
            if rel=='FULL_ARCHIVE_MANIFEST.json':continue
            expected=manifest[rel];assert member.size==expected['bytes']
            with t.extractfile(member) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected['sha256']
            count+=1
    assert count==len(files)
    result=dict(archive=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),verified_members=count,all_member_hashes_match=True,official_result=None)
    (root/'FULL_ARCHIVE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
