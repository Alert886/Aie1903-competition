"""Download only pinned official source archive and two allowlisted checkpoint files."""
from pathlib import Path
import urllib.request,json,hashlib,tarfile,time
ROOT=Path(__file__).resolve().parent
CODE='cfd46d4510ed8896f263116f32928eede05b0a75'
MODEL='30f43ff08c8494f4943ae1521e9d4e94a0fbb389'
WEIGHT_SHA='fb5652a3db8ea572606221b7cb1e77bb8962b168e4d4cc752cf31ceb04074669'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def fetch(url,path):
    if path.exists():return
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.download')
    req=urllib.request.Request(url,headers={'User-Agent':'aie1903-research/1.0'})
    with urllib.request.urlopen(req,timeout=90) as r,temp.open('wb') as f:
        for b in iter(lambda:r.read(1<<20),b''):f.write(b)
    temp.replace(path)
    print('DOWNLOADED',path.name,path.stat().st_size,flush=True)
def main():
    checkpoint=ROOT/'checkpoint';archive=ROOT/'source'/f'uni2ts-{CODE}.tar.gz'
    fetch(f'https://codeload.github.com/SalesforceAIResearch/uni2ts/tar.gz/{CODE}',archive)
    for name in ['config.json','model.safetensors']:
        fetch(f'https://huggingface.co/Salesforce/moirai-2.0-R-small/resolve/{MODEL}/{name}',checkpoint/name)
    assert sha(checkpoint/'model.safetensors')==WEIGHT_SHA
    vendor=ROOT/'vendor';expected=vendor/f'uni2ts-{CODE}'
    if not expected.exists():
        vendor.mkdir(exist_ok=True)
        with tarfile.open(archive,'r:gz') as tf:tf.extractall(vendor,filter='data')
    assert expected.is_dir()
    config=json.loads((checkpoint/'config.json').read_text())
    assert config['quantile_levels']==[.1,.2,.3,.4,.5,.6,.7,.8,.9] and config['patch_size']==16
    lock={'created_unix':time.time(),'official_repository':'https://github.com/SalesforceAIResearch/uni2ts','code_revision':CODE,
        'official_model':'Salesforce/moirai-2.0-R-small','model_revision':MODEL,'model_parameter_count':11387208,
        'weight_size_bytes':45557824,'weight_dtype':'F32','checkpoint_allowlist':['config.json','model.safetensors'],
        'source_archive_sha256':sha(archive),'checkpoint_sha256':{n:sha(checkpoint/n) for n in ['config.json','model.safetensors']},
        'config':config,'source_package_relative':expected.relative_to(ROOT).as_posix(),
        'python_requirement':'>=3.10','official_torch_constraint':'>=2.1,<2.5',
        'compatibility_plan':'Isolated environment using existing supported5090torch2.11cu128 through.pth; fixed source install--no-deps; explicit inference dependencies; CPU/GPU smoke determines compatibility. Do not downgrade sharedtorch.',
        'quantile_support':'All requested0.3/0.4/0.5 are native; directforecast64steps then official recursive quantile procedure to289. Univariate predict API with217series in batches.',
        'pretraining_cost':'unknown','model_code_modified':False}
    path=ROOT/'source_lock.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['checkpoint_sha256']==lock['checkpoint_sha256'] and old['source_archive_sha256']==lock['source_archive_sha256']
    else:path.write_text(json.dumps(lock,indent=2),encoding='utf-8')
    print('LOCKED',CODE,MODEL,WEIGHT_SHA,flush=True)

if __name__=='__main__':main()
