"""Download pinned official config/weights only; resume safely and verify SHA256."""
from pathlib import Path
import argparse,json,hashlib,time,urllib.request
ROOT=Path(__file__).resolve().parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('destination',type=Path);a=ap.parse_args();a.destination.mkdir(parents=True,exist_ok=True)
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'));checkpoint=p['checkpoint'];receipt={}
    for name,info in checkpoint['files'].items():
        target=a.destination/name;part=target.with_suffix(target.suffix+'.part')
        if target.exists():
            assert target.stat().st_size==info['bytes'] and sha(target)==info['sha256'];receipt[name]=info;print('VERIFIED_EXISTING',name,flush=True);continue
        for attempt in range(5):
            try:
                start=part.stat().st_size if part.exists() else 0
                if start==info['bytes']:break
                assert start<info['bytes']
                headers={'Range':f'bytes={start}-'} if start else {}
                url=f"https://huggingface.co/{checkpoint['repository']}/resolve/{checkpoint['revision']}/{name}?download=true"
                request=urllib.request.Request(url,headers=headers)
                with urllib.request.urlopen(request,timeout=120) as r:
                    if start and r.status!=206:raise RuntimeError('Server refused resume; preserving partial file')
                    count=start;threshold=((count//(256<<20))+1)*(256<<20);t=time.monotonic()
                    with part.open('ab' if start else 'wb') as out:
                        while block:=r.read(8<<20):
                            out.write(block);count+=len(block)
                            if count>=threshold:print('PROGRESS',name,count,info['bytes'],'MiBps',round((count-start)/(1<<20)/max(time.monotonic()-t,.001),2),flush=True);threshold+=256<<20
                break
            except Exception as e:
                print('RETRY',name,attempt+1,type(e).__name__,str(e),flush=True)
                if attempt==4:raise
                time.sleep(2)
        assert part.stat().st_size==info['bytes'];h=sha(part);assert h==info['sha256']
        part.replace(target);receipt[name]=info;print('VERIFIED',name,info['bytes'],h,flush=True)
    (a.destination/'download_receipt.json').write_text(json.dumps(dict(protocol_sha256=sha(ROOT/'protocol.json'),repository=checkpoint['repository'],revision=checkpoint['revision'],files=receipt),indent=2)+'\n')
if __name__=='__main__':main()
