"""Resume the interrupted archived TimesFM download with verified HTTP ranges."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import time
import urllib.request
import httpx

ROOT=Path('/root/aie1903_round41/models/timesfm-3')
SIZE=1322898824
DIGEST='a7592b0a8432baee54483254e5647856911ce69e09d09a9bb65904b2d98f17da'
URL='https://huggingface.co/google/timesfm-3.0-pytorch/resolve/43046b85ec22d584a13f8098c2ed39c889e129c2/model.safetensors?download=true'
CLIENT=httpx.Client(follow_redirects=True,timeout=60,limits=httpx.Limits(max_connections=2,max_keepalive_connections=2))


def part(bounds):
    lo,hi=bounds;path=ROOT/f'part_{lo}_{hi}'
    if path.exists() and path.stat().st_size==hi-lo+1:return path
    # Keep partially completed ranges; small requests avoid the observed long stalls.
    while not path.exists() or path.stat().st_size<hi-lo+1:
        start=lo+(path.stat().st_size if path.exists() else 0);end=min(start+4*1024*1024-1,hi)
        for attempt in range(3):
            try:
                with CLIENT.stream('GET',URL,headers={'Range':f'bytes={start}-{end}'}) as response:
                    assert response.status_code==206 and response.headers['Content-Range']==f'bytes {start}-{end}/{SIZE}'
                    data=response.read()
                assert len(data)==end-start+1
                with path.open('ab') as output:output.write(data)
                break
            except Exception:
                if attempt==2:raise
                time.sleep(2)
    assert path.stat().st_size==hi-lo+1
    print('PART_COMPLETE',lo,hi,flush=True);return path


def main():
    prefix=ROOT/'model.safetensors.partial';offset=prefix.stat().st_size
    assert 0<offset<SIZE
    bounds=[(lo,min(lo+32*1024*1024,SIZE)-1) for lo in range(offset,SIZE,32*1024*1024)]
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:parts=list(pool.map(part,bounds))
    output=ROOT/'model.safetensors.assembling';digest=hashlib.sha256()
    with output.open('wb') as dest:
        for p in [prefix,*parts]:
            with p.open('rb') as src:
                while data:=src.read(8*1024*1024):dest.write(data);digest.update(data)
    assert output.stat().st_size==SIZE and digest.hexdigest()==DIGEST
    output.replace(ROOT/'model.safetensors')
    (ROOT/'verified.json').write_text(json.dumps(dict(sha256=DIGEST,bytes=SIZE,resumed_prefix_bytes=offset,seconds=time.monotonic()-start)))
    print('TIMESFM_VERIFIED',SIZE,round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':main()
