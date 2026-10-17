"""Only pinned official safetensors; streamed size/hash checked before final rename."""
from pathlib import Path
import json,urllib.request,hashlib,time
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    p=json.loads((ROOT/'protocol.json').read_text());records=[]
    for size,m in p['models'].items():
        dest=ROOT/'checkpoint'/size/'model.safetensors';url=f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/model.safetensors?download=true"
        if not dest.exists():
            temp=dest.with_suffix('.part');start=time.monotonic();n=0
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'aie1903-fixed-research'}),timeout=120) as response,temp.open('wb') as out:
                while block:=response.read(1<<20):
                    out.write(block);n+=len(block)
                    if n%(128<<20)==0:print('DOWNLOAD',size,n,'/',m['bytes'],flush=True)
            assert temp.stat().st_size==m['bytes'] and sha(temp)==m['sha256'];temp.rename(dest)
            print('DOWNLOADED',size,time.monotonic()-start,flush=True)
        assert dest.stat().st_size==m['bytes'] and sha(dest)==m['sha256'];records.append(dict(model=size,repo=m['repo'],revision=m['revision'],bytes=m['bytes'],sha256=m['sha256']))
    (ROOT/'download_receipt.json').write_text(json.dumps(dict(protocol_sha256=sha(ROOT/'protocol.json'),models=records),indent=2)+'\n')
    print('DOWNLOAD_GUARD_PASS',flush=True)
if __name__=='__main__':main()
