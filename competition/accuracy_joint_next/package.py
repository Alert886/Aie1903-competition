"""Package and verify the completed accuracy round, excluding unrelated host files."""
from pathlib import Path
import argparse,hashlib,json,zipfile
ROOT=Path(__file__).resolve().parent;PARENT=ROOT.parent
FOLDERS=['accuracy_joint_next','fusion_accuracy_next','foundation_scale_next']
ALLOWED={'.py','.json','.npy','.csv','.md','.txt','.log','.png','.ipynb','.yaml','.yml'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack():
    files=[]
    for name in FOLDERS:
        files += [p for p in (PARENT/name).rglob('*') if p.is_file() and p.suffix in ALLOWED
                  and p.name!='delivery_manifest.json' and not any(x in ['.venv','checkpoint','__pycache__'] or x.startswith('.!!!') for x in p.parts)]
    manifest={'files':{p.relative_to(PARENT).as_posix():digest(p) for p in files},
        'pure_delivery_manifest_sha256':digest(PARENT/'lstm_accuracy_next/delivery_manifest.json'),
        'pure_delivery':'Separate verified pure-LSTM directory already on both hosts; not duplicated in this archive.',
        'checkpoint':'Public pinned weights stay on server; bootstrap_remote.py downloads exact frozen revision with hash checks.',
        'competition_submitted':False}
    path=ROOT/'delivery_manifest.json';path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    with zipfile.ZipFile(ROOT/'accuracy_delivery.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in files+[path]:z.write(p,p.relative_to(PARENT).as_posix())
    print('PACKED',len(files),'bytes',(ROOT/'accuracy_delivery.zip').stat().st_size)
def verify():
    manifest=json.loads((ROOT/'delivery_manifest.json').read_text(encoding='utf-8'))
    for name,sha in manifest['files'].items():
        p=(PARENT/name).resolve();assert p.is_relative_to(PARENT.resolve()) and digest(p)==sha,name
    assert digest(PARENT/'lstm_accuracy_next/delivery_manifest.json')==manifest['pure_delivery_manifest_sha256']
    print('DELIVERY_VERIFIED',len(manifest['files']))
def install():
    with zipfile.ZipFile(ROOT/'accuracy_delivery.zip') as z:
        manifest=json.loads(z.read('accuracy_joint_next/delivery_manifest.json'))
        assert set(z.namelist())==set(manifest['files'])|{'accuracy_joint_next/delivery_manifest.json'}
        for name,sha in manifest['files'].items():
            p=(PARENT/name).resolve();assert p.is_relative_to(PARENT.resolve())
            assert not any(x.startswith('.!!!') for x in Path(name).parts)
            assert hashlib.sha256(z.read(name)).hexdigest()==sha
        for name in z.namelist():
            p=PARENT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
    verify()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['pack','verify','install']);a=parser.parse_args();globals()[a.command]()
