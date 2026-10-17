"""Download only pinned public model files and two official PyPI wheels."""
from pathlib import Path
import urllib.request,json,hashlib,time
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def download(url,path,size,digest):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.stat().st_size==size and sha(path)==digest;return
    tmp=path.with_suffix(path.suffix+'.partial');start=time.monotonic();last=0
    with urllib.request.urlopen(url,timeout=180) as source,tmp.open('wb') as target:
        while True:
            chunk=source.read(4*1024**2)
            if not chunk:break
            target.write(chunk)
            if time.monotonic()-last>15:print('DOWNLOAD',path.name,target.tell(),size,flush=True);last=time.monotonic()
    assert tmp.stat().st_size==size and sha(tmp)==digest
    tmp.rename(path);print('VERIFIED',path.name,size,round(time.monotonic()-start,2),flush=True)
def main():
    p=json.loads((ROOT/'protocol.json').read_text());base=f"https://huggingface.co/{p['checkpoint']['repo']}/resolve/{p['checkpoint']['revision']}"
    records={}
    for name,info in p['checkpoint']['files'].items():
        download(base+'/'+name,ROOT/'checkpoint'/name,info['bytes'],info['sha256']);records[name]=info
    wheels=[]
    # Runtime fixed by protocol; auxiliary rotary pin chosen before any forecast.
    for package,version in [('tfc-t0','0.6.0'),('rotary-embedding-torch','0.8.9')]:
        with urllib.request.urlopen(f'https://pypi.org/pypi/{package}/{version}/json',timeout=60) as r:m=json.load(r)
        write(ROOT/'metadata'/f'{package}-{version}-pypi.json',m)
        matches=[f for f in m['urls'] if f['filename'].endswith('py3-none-any.whl')];assert len(matches)==1
        f=matches[0];download(f['url'],ROOT/'wheels'/f['filename'],f['size'],f['digests']['sha256'])
        wheels.append(dict(package=package,version=version,filename=f['filename'],bytes=f['size'],sha256=f['digests']['sha256'],requires_dist=m['info']['requires_dist']))
    write(ROOT/'download_receipt.json',dict(created_unix=time.time(),protocol_sha256=sha(ROOT/'protocol.json'),checkpoint=records,wheels=wheels,pretrained_weights_excluded_from_delivery=True))
if __name__=='__main__':main()
