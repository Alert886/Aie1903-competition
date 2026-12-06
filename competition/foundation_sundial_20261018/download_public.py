"""Only public fixed-revision model/source files and pinned minimal dependency wheels."""
from pathlib import Path
import json,time,hashlib,urllib.request
ROOT=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def download(url,path,size,digest):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert (size is None or path.stat().st_size==size) and sha(path)==digest;return
    part=path.with_suffix(path.suffix+'.partial');start=time.monotonic();last=0
    with urllib.request.urlopen(url,timeout=180) as src,part.open('wb') as out:
        while True:
            chunk=src.read(4*1024**2)
            if not chunk:break
            out.write(chunk)
            if time.monotonic()-last>15:print('DOWNLOAD',path.name,out.tell(),size,flush=True);last=time.monotonic()
    assert (size is None or part.stat().st_size==size) and sha(part)==digest;part.rename(path)
    print('VERIFIED',path.name,path.stat().st_size,round(time.monotonic()-start,2),flush=True)
def main():
    p=json.loads((ROOT/'protocol.json').read_text());m=p['model'];base=f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}"
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{m['repo']}/revision/{m['revision']}?blobs=true",timeout=60) as r:meta=json.load(r)
    assert meta['sha']==m['revision'] and meta['cardData']['license']=='apache-2.0';write(ROOT/'metadata/huggingface_model.json',meta)
    files={**m['reviewed_source_sha256'],'model.safetensors':m['sha256']};records={}
    for name,digest in files.items():
        info=next(x for x in meta['siblings'] if x['rfilename']==name);path=ROOT/'checkpoint'/name
        download(base+'/'+name,path,info['size'],digest);records[name]=dict(bytes=path.stat().st_size,sha256=sha(path))
    wheels=[]
    for package,version in [('transformers','4.40.1'),('huggingface-hub','0.24.7'),('tokenizers','0.19.1')]:
        with urllib.request.urlopen(f'https://pypi.org/pypi/{package}/{version}/json',timeout=60) as r:pm=json.load(r)
        write(ROOT/'metadata'/f'{package}-{version}-pypi.json',pm)
        matches=[f for f in pm['urls'] if f['filename'].endswith('py3-none-any.whl')] if package!='tokenizers' else [f for f in pm['urls'] if 'cp312-cp312-manylinux' in f['filename'] and f['filename'].endswith('x86_64.whl')]
        assert len(matches)==1,[f['filename'] for f in matches];f=matches[0]
        download(f['url'],ROOT/'wheels'/f['filename'],f['size'],f['digests']['sha256']);wheels.append(dict(package=package,version=version,filename=f['filename'],bytes=f['size'],sha256=f['digests']['sha256'],requires_dist=pm['info']['requires_dist']))
    write(ROOT/'download_receipt.json',dict(created_unix=time.time(),protocol_sha256=sha(ROOT/'protocol.json'),checkpoint=records,wheels=wheels))
if __name__=='__main__':main()
