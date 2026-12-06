import sys,hashlib,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch01'))
from common import read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for o in (861,1150):
        p=HERE.parent/'batch33/inputs'/f'{o}.npz';m=read(p.with_suffix('.json'))
        assert sha(p)==m['input_sha256']
        dest=HERE/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True);shutil.copyfile(p,dest)
        write(dest.with_suffix('.json'),{**m,'plan_sha256':sha(HERE/'PREDECLARED.json'),'no_new_sunday_access':True})
    shutil.copyfile(HERE.parent/'batch33/source_reference.json',HERE/'source_reference.json')
    refs=read(HERE/'VENDOR_SOURCE.json')
    for path,m in refs['files'].items():
        body=(HERE/path).read_bytes();blob=hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()
        if m.get('github_blob_sha'):assert blob==m['github_blob_sha'],(path,blob)
        assert sha(HERE/path)==m['sha256']
    assert read(HERE/'model_config.json')['weights_sha256']==read(HERE/'PREDECLARED.json')['checkpoint']['sha256']
    print('Prepared existing33prefixes; vendored officialsource exactblobs, publiccheckpoint pinned.')
if __name__=='__main__':main()
