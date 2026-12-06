"""Use local machine's working official Hugging Face TLS route; no auth or TLS bypass."""
from pathlib import Path
import urllib.request,json,time,hashlib,concurrent.futures
ROOT=Path(__file__).resolve().parents[1]
MODELS={
'toto22m':('Datadog/Toto-2.0-22m','685e4ae3e2be8d8998025e53dd98e7fdcb296a89'),
't0beta':('theforecastingcompany/t0-beta','941e522547ec63f0f2aad57089fa0f5b8498bdf8'),
'toto1b':('Datadog/Toto-2.0-1B','1604e1a5242884fb9848f88c4ced14f4dc62d9d3'),
'toto25b':('Datadog/Toto-2.0-2.5B','51a2812bbe449437c01b79c0e425ed578f335f5b'),
'tirex2':('NX-AI/TiRex-2','30788a311699acba7e6393ad9700ea7b7cb9bb2d'),
'granite':('ibm-granite/granite-timeseries-patchtst-fm-r2','b125275f9204d37cbb81fe47b9cf5e08a521e829'),
'tempopfn':('AutoML-org/TempoPFN','f88ff0ab3231415e48e55c9dc9d4f636e7200ea5'),
'timesfm25':('google/timesfm-2.5-200m-transformers','5a9806b9b291fad9233b5249d88263f1846304d3')}
def one(name,item):
 repo,rev=item;folder=ROOT/'models'/name;folder.mkdir(parents=True,exist_ok=True)
 api=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{rev}',timeout=30))
 entries=[x['rfilename'] for x in api['siblings'] if x['rfilename'].endswith(('.json','.safetensors','.pth'))]
 for file in entries:
  p=folder/file;p.parent.mkdir(parents=True,exist_ok=True)
  if p.exists() and p.with_suffix(p.suffix+'.receipt.json').exists():continue
  tick=time.time();req=urllib.request.Request(f'https://huggingface.co/{repo}/resolve/{rev}/{file}')
  with urllib.request.urlopen(req,timeout=120) as r,open(p.with_suffix(p.suffix+'.partial'),'wb') as f:
   digest=hashlib.sha256();n=0
   while data:=r.read(8*1024*1024):f.write(data);digest.update(data);n+=len(data)
   expected=r.headers.get('Content-Length');assert expected is None or n==int(expected)
  p.with_suffix(p.suffix+'.partial').replace(p)
  p.with_suffix(p.suffix+'.receipt.json').write_text(json.dumps(dict(repo=repo,revision=rev,file=file,bytes=n,sha256=digest.hexdigest(),seconds=time.time()-tick),indent=2))
  print('FETCHED',name,file,n,time.time()-tick,flush=True)
 return name
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  work={pool.submit(one,n,v):n for n,v in MODELS.items()}
  for f in concurrent.futures.as_completed(work):
   try:print('COMPLETE',f.result(),flush=True)
   except Exception as e:print('FAILED',work[f],repr(e),flush=True)
