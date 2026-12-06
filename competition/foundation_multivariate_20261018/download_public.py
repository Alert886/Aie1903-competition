"""Download only two pinned public files, usable on a host with HF connectivity."""
from pathlib import Path
import urllib.request, json, hashlib, argparse

REPO='NX-AI/TiRex-2'
REVISION='30788a311699acba7e6393ad9700ea7b7cb9bb2d'

def main():
    p=argparse.ArgumentParser();p.add_argument('destination');args=p.parse_args()
    root=Path(args.destination);root.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true',timeout=60) as f:
        meta=json.load(f)
    assert meta['sha']==REVISION
    files={}
    for name in ['config.json','model.safetensors']:
        target=root/name
        if not target.exists():
            with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}',timeout=120) as response, target.with_suffix(target.suffix+'.part').open('wb') as out:
                while block:=response.read(4<<20):out.write(block)
            target.with_suffix(target.suffix+'.part').replace(target)
        digest=hashlib.sha256(target.read_bytes()).hexdigest()
        record=next(s for s in meta['siblings'] if s['rfilename']==name)
        if 'lfs' in record:assert digest==record['lfs']['sha256']
        files[name]=digest;print(name,target.stat().st_size,digest,flush=True)
    (root/'download_receipt.json').write_text(json.dumps(dict(repository=REPO,revision=REVISION,files=files),indent=2),encoding='utf-8')

if __name__=='__main__':main()
