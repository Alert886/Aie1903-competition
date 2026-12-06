"""Hash and package this incremental experiment without temporary transfer archives."""
import argparse,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def files():
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(ROOT)
        if any(x in ['__pycache__','tmp','.ipynb_checkpoints'] for x in rel.parts):continue
        if p.suffix in ['.zip','.tar','.gz','.pyc'] or p.name.startswith('delivery_manifest'):continue
        yield p

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['create','verify']);a=parser.parse_args()
    manifest=ROOT/'delivery_manifest.json'
    if a.mode=='verify':
        m=json.loads(manifest.read_text(encoding='utf-8'))
        for name,record in m['files'].items():
            path=ROOT/name
            assert path.is_file() and path.stat().st_size==record['bytes'] and sha(path)==record['sha256'],name
        print('VERIFIED',len(m['files']),'files');return
    content=list(files());records={str(p.relative_to(ROOT)).replace('\\','/'):{'sha256':sha(p),'bytes':p.stat().st_size} for p in content}
    manifest.write_text(json.dumps({'kind':'Incremental fusion_next project; needs previous sibling projects and caches',
        'not_submitted':True,'files':records},ensure_ascii=False,indent=2),encoding='utf-8')
    target=ROOT/'runs/aie1903_next_delivery_20261013.zip';assert not target.exists()
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in content+[manifest]:z.write(p,'fusion_next/'+str(p.relative_to(ROOT)).replace('\\','/'))
    with zipfile.ZipFile(target) as z:assert z.testzip() is None
    (ROOT/'delivery_manifest.archive.json').write_text(json.dumps({'file':target.name,'bytes':target.stat().st_size,'sha256':sha(target)},indent=2),encoding='utf-8')
    print('PACKAGED',len(content),target.stat().st_size,sha(target))

if __name__=='__main__':main()
