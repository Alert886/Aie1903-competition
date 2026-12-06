"""Fetch the same public model revisions tested in the legacy project."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,time
from huggingface_hub import snapshot_download
ROOT=Path(__file__).resolve().parent
MODELS={
 'toto1b':('Datadog/Toto-2.0-1B','1604e1a5242884fb9848f88c4ced14f4dc62d9d3'),
 'toto25b':('Datadog/Toto-2.0-2.5B','51a2812bbe449437c01b79c0e425ed578f335f5b'),
 'tirex2':('NX-AI/TiRex-2','30788a311699acba7e6393ad9700ea7b7cb9bb2d'),
 'granite':('ibm-granite/granite-timeseries-patchtst-fm-r2','b125275f9204d37cbb81fe47b9cf5e08a521e829'),
 'moirai':('Salesforce/moirai-2.0-R-small','30f43ff08c8494f4943ae1521e9d4e94a0fbb389'),
 'timemoe50':('Maple728/TimeMoE-50M','446753ee48ff3726d0606a81d0092d54acee995e'),
 'timemoe200':('Maple728/TimeMoE-200M','794591bfeb1225fdf742cec0f4c71f20c3f3b87e'),
 'sundial':('thuml/sundial-base-128m','3212e42564493f520593e5414af4367fc4b49226'),
 't0':('theforecastingcompany/t0-gamma','e08aee083778f1f32da4974c0a34276776a35c52'),
 'tabicl':('jingang/TabICL','4dcd344ece2c00be9e831fdd35bed57b5ad83e19'),
 'tempopfn':('AutoML-org/TempoPFN','f88ff0ab3231415e48e55c9dc9d4f636e7200ea5'),
 'timesfm25':('google/timesfm-2.5-200m-transformers','5a9806b9b291fad9233b5249d88263f1846304d3')}

def one(name,item):
    repo,rev=item;t=time.time();folder=ROOT/'models'/name;folder.mkdir(parents=True,exist_ok=True)
    patterns=['*.json','*.safetensors','*.bin','*.pt','*.py','LICENSE*','README.md']
    if name=='tabicl':patterns=['tabicl-regressor-v2-20260212.ckpt','README.md','LICENSE*']
    if name=='tempopfn':patterns=['*.json','*.safetensors','*.pt','*.ckpt','README.md']
    snapshot_download(repo,revision=rev,local_dir=folder,allow_patterns=patterns,max_workers=3)
    receipt=dict(repo=repo,revision=rev,seconds=time.time()-t,files=[str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and '.cache' not in p.parts])
    (folder/'receipt.json').write_text(json.dumps(receipt,indent=2));return receipt

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(one,n,v):n for n,v in MODELS.items()}
        for f in as_completed(futures):
            name=futures[f]
            try:print('DOWNLOADED',name,f.result()['seconds'],flush=True)
            except Exception as e:
                print('DOWNLOAD_FAILED',name,repr(e),flush=True)
                (ROOT/'models'/name/'failure.json').write_text(json.dumps(dict(error=repr(e)),indent=2))
