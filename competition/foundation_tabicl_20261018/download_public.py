"""Download only fixed, public official checkpoint after protocol approval."""
from pathlib import Path
import hashlib,json,urllib.request,time
ROOT=Path(__file__).resolve().parent
def main():
    p=json.loads((ROOT/'proposal.json').read_text(encoding='utf-8'));m=p['model'];dest=ROOT/'checkpoint'/m['filename'];dest.parent.mkdir(parents=True,exist_ok=True)
    assert not dest.exists();tmp=dest.with_suffix('.partial');assert not tmp.exists()
    url=f"https://huggingface.co/{m['repository']}/resolve/{m['revision']}/{m['filename']}";h=hashlib.sha256();n=0;start=time.time()
    with urllib.request.urlopen(url,timeout=120) as source,tmp.open('wb') as out:
        while b:=source.read(1<<20):out.write(b);h.update(b);n+=len(b)
    assert n==m['bytes'] and h.hexdigest()==m['sha256'];tmp.replace(dest)
    (ROOT/'download_receipt.json').write_text(json.dumps(dict(url=url,repository=m['repository'],revision=m['revision'],bytes=n,sha256=h.hexdigest(),seconds=time.time()-start,authenticated=False,public=True),indent=2)+'\n',encoding='utf-8')
    print('PUBLIC_CHECKPOINT_VERIFIED',n,h.hexdigest(),flush=True)
if __name__=='__main__':main()
