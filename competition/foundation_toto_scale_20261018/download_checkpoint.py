"""Pinned official Toto 2 checkpoint. Stream data and verify official LFS SHA256."""
from pathlib import Path
import urllib.request,json,hashlib,argparse
REPO='Datadog/Toto-2.0-2.5B'
REVISION='51a2812bbe449437c01b79c0e425ed578f335f5b'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('destination');args=p.parse_args()
    root=Path(args.destination);root.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true',timeout=60) as f:m=json.load(f)
    assert m['sha']==REVISION
    files={}
    for name in ['config.json','model.safetensors']:
        dest=root/name
        if not dest.exists():
            with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}',timeout=120) as r,dest.with_suffix('.part').open('wb') as f:
                count=0;threshold=1<<30
                while block:=r.read(8<<20):
                    f.write(block);count+=len(block)
                    if count>=threshold:print('DOWNLOADED_GIB',count/(1<<30),flush=True);threshold+=1<<30
            dest.with_suffix('.part').replace(dest)
        h=sha(dest);item=next(s for s in m['siblings'] if s['rfilename']==name)
        if 'lfs' in item:assert h==item['lfs']['sha256']
        files[name]=h;print('VERIFIED',name,dest.stat().st_size,h,flush=True)
    (root/'download_receipt.json').write_text(json.dumps(dict(repository=REPO,revision=REVISION,files=files),indent=2))
if __name__=='__main__':main()
