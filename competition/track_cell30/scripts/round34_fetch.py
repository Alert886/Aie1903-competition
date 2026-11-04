"""Download two pinned official models and source distributions; no dataset upload."""
from pathlib import Path
import urllib.request,json,hashlib,concurrent.futures,time,zipfile
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'round34_cell30_experts_20261103'
MODELS={
 'timestral':dict(repo='mistralai/Timestral-209M',revision='9874d252ab0aae16f7f7c999f98f98d6ad7d8365',
    source='mistralai/timestral',commit='a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff'),
 't0gamma':dict(repo='theforecastingcompany/t0-gamma',revision='e08aee083778f1f32da4974c0a34276776a35c52',
    source='theforecastingcompany/tfc-t0',commit='5896313cf7a5da5e320a9070c2aff0f8fed79747')}

def download(url,path):
    path.parent.mkdir(parents=True,exist_ok=True);receipt=path.with_suffix(path.suffix+'.receipt.json')
    if path.exists() and receipt.exists():return
    start=time.monotonic();tmp=path.with_suffix(path.suffix+'.partial');digest=hashlib.sha256();count=0
    with urllib.request.urlopen(url,timeout=90) as r,tmp.open('wb') as f:
        while chunk:=r.read(8*1024*1024):f.write(chunk);digest.update(chunk);count+=len(chunk)
        size=r.headers.get('Content-Length');assert size is None or count==int(size)
    tmp.replace(path);receipt.write_text(json.dumps(dict(url=url,bytes=count,sha256=digest.hexdigest(),seconds=time.monotonic()-start),indent=2))
    print('DOWNLOADED',path.name,count,round(time.monotonic()-start,2),flush=True)

def fetch(name,meta):
    for file in ['config.json','model.safetensors','README.md','LICENSE']:
        download(f'https://huggingface.co/{meta["repo"]}/resolve/{meta["revision"]}/{file}',OUT/'models'/name/file)
    package=OUT/'vendor'/f'{name}.zip'
    download(f'https://codeload.github.com/{meta["source"]}/zip/{meta["commit"]}',package)
    with zipfile.ZipFile(package) as z:
        root=(OUT/'vendor').resolve()
        for item in z.namelist():assert (root/item).resolve().is_relative_to(root)
        z.extractall(root)
    print('READY',name,flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True);(OUT/'model_sources.json').write_text(json.dumps(MODELS,indent=2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for future in concurrent.futures.as_completed([pool.submit(fetch,*x) for x in MODELS.items()]):future.result()
