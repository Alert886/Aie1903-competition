"""Probe unchanged installed APIs before acquiring the newly public F16 asset."""
import sys,json,time,hashlib,urllib.request,importlib.metadata,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor/src'))
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def main():
    import torch
    from pathfm.loading import build_model
    from pathfm import PathFMPipeline
    torch.set_num_threads(4);torch.manual_seed(42)
    cfg=json.loads((HERE/'model_config.json').read_text());model=build_model(cfg)
    pipe=PathFMPipeline(model,num_samples=2,amp=False)
    assert model.max_output_patches==30 and pipe.model_prediction_length==480
    params=sum(p.numel() for p in model.parameters());assert params==cfg['parameters']
    write(HERE/'API_PROBE.json',{'status':'passed','import_and_build_without_realdata':True,'random_initialization_never_scored':True,
        'parameter_count':params,'native_horizon':pipe.model_prediction_length,'torch':torch.__version__,
        'chronos':importlib.metadata.version('chronos-forecasting'),'transformers':importlib.metadata.version('transformers'),
        'dependencies_installed_or_changed':False,'thirdparty_source_unmodified':True})
    del model,pipe
    plan=json.loads((HERE/'PREDECLARED.json').read_text());cp=plan['checkpoint'];weights=HERE/'weights';weights.mkdir(exist_ok=True)
    target=weights/'model.safetensors'
    if target.exists():raise FileExistsError(target)
    assert shutil.disk_usage(HERE).free>cp['bytes']*2
    partial=weights/'model.safetensors.partial';assert not partial.exists()
    url=f"https://huggingface.co/{cp['repo']}/resolve/{cp['revision']}/model.safetensors"
    t=time.perf_counter();size=0;h=hashlib.sha256()
    with urllib.request.urlopen(url,timeout=60) as src,partial.open('xb') as dest:
        while True:
            b=src.read(8*1024**2)
            if not b:break
            dest.write(b);h.update(b);size+=len(b)
            if size%(128*1024**2)<8*1024**2:print('PUBLIC_WEIGHT_BYTES',size,flush=True)
    assert size==cp['bytes'] and h.hexdigest()==cp['sha256'],(size,h.hexdigest())
    partial.rename(target);shutil.copyfile(HERE/'model_config.json',weights/'config.json')
    write(HERE/'SETUP_TERMINAL.json',{'status':'complete','download_seconds':time.perf_counter()-t,'bytes':size,'sha256':h.hexdigest(),
        'model_revision':cp['revision'],'new_packages_installed':[],'existing_runtime_unchanged':True})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'SETUP_TERMINAL.json',{'status':'failed','error':repr(e)});raise
