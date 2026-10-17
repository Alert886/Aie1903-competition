"""Pinned Toto2.5B, one configuration matching frozen 1B raw_joint_c576."""
from pathlib import Path
import sys,os,json,time,argparse,importlib.util,importlib.metadata as metadata
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4');sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'))
import common as c
import numpy as np
CFG=dict(name='raw_joint_c576',transform='raw',group='joint',context=576)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):c.write_json(p,x)
def guard(checkpoint=True):
    p=read(ROOT/'protocol.json');reg=read(ROOT/'source_registration.json');assert reg['protocol_sha256']==c.sha(ROOT/'protocol.json') and p['data']==c.Data().fingerprint
    for group in ['source_sha256','development_input_sha256']:
        for path,h in reg[group].items():assert c.sha(PROJECT/path)==h,path
    if checkpoint:
        for name,info in p['checkpoint']['files'].items():
            f=ROOT/'checkpoint'/name;assert f.stat().st_size==info['bytes'] and c.sha(f)==info['sha256']
    return p,reg
def inputs(values,origin):
    past=values[:origin].copy();scale=np.maximum(past.mean(0),1.);x=past[-576:];x=x[-(len(x)//32)*32:]
    return x.T.astype(np.float32),scale
def old_input_check(values,o):
    spec=importlib.util.spec_from_file_location('fixed_toto1b_input_source',PROJECT/'foundation_toto_20261018/run_v2.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    a=inputs(values,o);b=old.inputs(values,o,CFG);assert np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1]);return a
def forward(model,x):
    import torch
    target=torch.as_tensor(x[None],device='cuda');torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
    with torch.inference_mode():
        result=model.forecast(dict(target=target,target_mask=torch.ones_like(target,dtype=torch.bool),series_ids=torch.zeros(target.shape[:2],dtype=torch.long,device='cuda')),horizon=289,decode_block_size=None,has_missing_values=False)
        a=result.float().cpu().numpy();assert a.shape==(9,1,217,289)
    torch.cuda.synchronize();elapsed=time.monotonic()-start;peak=torch.cuda.max_memory_allocated()
    raw=a.transpose(1,2,0,3).reshape(217,9,289).astype(np.float64);assert np.isfinite(raw).all()
    return np.maximum(raw,0),dict(inference_seconds=elapsed,peak_bytes=peak,negative_native_values=int((raw<0).sum()))
def save_prediction(o,p,stats,model):
    folder=ROOT/'runs/forecasts'/CFG['name'];folder.mkdir(parents=True,exist_ok=True);path=folder/f'{o}.npy'
    assert not path.exists();np.save(path,p)
    write(path.with_suffix('.json'),dict(origin=o,config=CFG,quantiles=[.1,.2,.3,.4,.5,.6,.7,.8,.9],sha256=c.sha(path),protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json'),parameters=sum(v.numel() for v in model.parameters()),prefix_mutation=True,input_identical_to_1B=True,**stats))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['dev','confirmation']);a=ap.parse_args();p,reg=guard()
    if a.mode=='confirmation':
        f=read(ROOT/'runs/frozen.json');assert f['selected'] and f['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
        origins=c.CONF+[1728]
    else:origins=c.DEV
    # CPU-only setup never enters this executable. Parent schedules invocation.
    import torch
    from toto2 import Toto2Model
    assert metadata.version('toto-2')=='2.0.0';torch.manual_seed(42);torch.set_num_threads(4)
    start=time.monotonic();model=Toto2Model.from_pretrained(ROOT/'checkpoint',local_files_only=True,token=False).to('cuda').eval();torch.cuda.synchronize();loadseconds=time.monotonic()-start
    write(ROOT/'environment_runtime.json',dict(versions={n:metadata.version(n) for n in ['torch','toto-2','numpy','pandas','scipy','dd-unit-scaling','gluonts']},cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),parameters=sum(v.numel() for v in model.parameters()),dtype=str(next(model.parameters()).dtype),load_seconds=loadseconds))
    data=c.Data();checks=[];repeat_reference=None
    for o in origins:
        path=ROOT/'runs/forecasts'/CFG['name']/f'{o}.npy'
        if path.exists():
            meta=read(path.with_suffix('.json'));assert meta['sha256']==c.sha(path) and meta['protocol_sha256']==c.sha(ROOT/'protocol.json') and meta['source_registration_sha256']==c.sha(ROOT/'source_registration.json');continue
        x,scale=old_input_check(data.values,o);altered=data.values.copy();altered[o:]=1e12;changed=inputs(altered,o)
        assert np.array_equal(x,changed[0]) and np.array_equal(scale,changed[1])
        result,stats=forward(model,x);save_prediction(o,result,stats,model)
        if o==720:
            again,_=forward(model,changed[0]);maxerr=float(abs(again-result).max());assert np.array_equal(again,result)
            checks.append(dict(origin=o,actual_prefix_mutation_forecast_max_error=maxerr,step289_max_error=float(abs(again[:,:,-1]-result[:,:,-1]).max())))
            repeat_reference=result.copy()
        print('FORECAST',o,stats,flush=True)
    if a.mode=='dev':
        if repeat_reference is None:repeat_reference=np.load(ROOT/'runs/forecasts/raw_joint_c576/720.npy',allow_pickle=False)
        del model
        import gc;gc.collect();torch.cuda.empty_cache()
        reloaded=Toto2Model.from_pretrained(ROOT/'checkpoint',local_files_only=True,token=False).to('cuda').eval()
        again,_=forward(reloaded,inputs(data.values,720)[0]);err=float(abs(again-repeat_reference).max());assert np.array_equal(again,repeat_reference)
        write(ROOT/'runs/model_verification.json',dict(passed=True,prefix_mutation_checks=checks,checkpoint_reload_max_error=err,step289_reload_max_error=float(abs(again[:,:,-1]-repeat_reference[:,:,-1]).max()),checkpoint_sha256=p['checkpoint']['files']['model.safetensors']['sha256'],protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json')))
    print('DONE',a.mode,flush=True)
if __name__=='__main__':main()
