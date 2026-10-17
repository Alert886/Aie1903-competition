"""Pinned Toto1B on lag288 changes; all reconstruction reads only visible values."""
from pathlib import Path
import sys,os,json,time,argparse,hashlib,importlib.metadata as metadata
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'innovation_20261018'))
import common as c
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):c.write_json(p,v)
def configs():return [dict(name=f'{t}_c{n}',transform=t,context=n) for t in ['difference','logratio','asinh_difference'] for n in [288,576]]
def inputs(values,o,cfg):
    past=np.ascontiguousarray(values[:o],dtype=np.float64)
    assert len(past)>=320 and past.shape[1]==217
    scale=np.maximum(past.mean(0),1.)
    delta=past[288:]-past[:-288]
    if cfg['transform']=='logratio':delta=np.log1p(past[288:])-np.log1p(past[:-288])
    elif cfg['transform']=='asinh_difference':delta=np.arcsinh(delta/scale)
    elif cfg['transform']!='difference':raise ValueError(cfg)
    n=min(len(delta),cfg['context'])//32*32
    x=np.ascontiguousarray(delta[-n:].T,dtype=np.float32)
    return x,past[-288:].copy(),scale
def restore(latent,last_day,scale,transform):
    """Latent is (289,217). Final step uses reconstructed first forecast, never y[o]."""
    assert latent.shape==(289,217) and last_day.shape==(288,217)
    p=np.empty_like(latent,dtype=np.float64)
    with np.errstate(over='raise',invalid='raise'):
        for h in range(289):
            base=last_day[h] if h<288 else p[h-288]
            if transform=='logratio':a=np.expm1(np.log1p(base)+latent[h])
            elif transform=='asinh_difference':a=base+np.sinh(latent[h])*scale
            elif transform=='difference':a=base+latent[h]
            else:raise ValueError(transform)
            p[h]=np.maximum(a,0)
    assert np.isfinite(p).all();return p
def guard(checkpoint=True):
    p=read(ROOT/'protocol.json');reg=read(ROOT/'source_registration.json')
    assert p['data']==c.Data().fingerprint and reg['protocol_sha256']==c.sha(ROOT/'protocol.json')
    for field in ['source_sha256','development_input_sha256']:
        for path,h in reg[field].items():assert c.sha(P/path)==h,path
    if checkpoint:
        for name,h in p['checkpoint']['files'].items():assert c.sha(P/'foundation_toto_20261018/checkpoint'/name)==h,name
    return p,reg
def forward(model,x):
    import torch
    target=torch.as_tensor(x[None],device='cuda');torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic()
    with torch.inference_mode():
        a=model.forecast(dict(target=target,target_mask=torch.ones_like(target,dtype=torch.bool),series_ids=torch.zeros(target.shape[:2],dtype=torch.long,device='cuda')),horizon=289,decode_block_size=None,has_missing_values=False)
        a=a.float().cpu().numpy();assert a.shape==(9,1,217,289)
    torch.cuda.synchronize()
    raw=a[:,0].transpose(1,0,2).copy();assert np.isfinite(raw).all()
    return raw,dict(inference_seconds=time.monotonic()-t,peak_bytes=torch.cuda.max_memory_allocated())
def save(o,cfg,raw,point,x,stats):
    folder=ROOT/'runs/forecasts'/cfg['name'];folder.mkdir(parents=True,exist_ok=True);path=folder/f'{o}.npy'
    assert not path.exists();np.save(path,point)
    native=ROOT/'runs/native'/cfg['name']/f'{o}.npy';native.parent.mkdir(parents=True,exist_ok=True);np.save(native,raw)
    write(path.with_suffix('.json'),dict(origin=o,config=cfg,sha256=c.sha(path),native_path=native.relative_to(P).as_posix(),native_sha256=c.sha(native),
        input_shape=list(x.shape),input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json'),
        prefix_mutation=True,median_index=4,step289='first reconstructed prediction plus predicted lag288 change; not a calibrated quantile of a sum',**stats))
def run(stage):
    protocol,reg=guard();cfgs=configs()
    verification_path=ROOT/f'runs/model_verification_{stage}.json'
    assert not verification_path.exists(),'Stage already verified; retain immutable report'
    if stage=='confirmation':
        f=read(ROOT/'runs/frozen.json');assert f['selected'] and f['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
        wanted={r['structure'].split('__')[0] for r in f['selected']};cfgs=[v for v in cfgs if v['name'] in wanted];origins=c.CONF+[1728]
    else:origins=c.DEV
    import torch,gc
    from toto2 import Toto2Model
    assert metadata.version('toto-2')=='2.0.0';torch.manual_seed(42);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checkpoint=P/'foundation_toto_20261018/checkpoint';t=time.monotonic()
    model=Toto2Model.from_pretrained(checkpoint,local_files_only=True,token=False).to('cuda').eval();torch.cuda.synchronize()
    write(ROOT/f'environment_{stage}.json',dict(python=sys.version,versions={n:metadata.version(n) for n in ['torch','toto-2','numpy','pandas','scipy']},gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,load_seconds=time.monotonic()-t,parameters=sum(v.numel() for v in model.parameters()),TF32=False))
    data=c.Data();checks=[]
    for cfg in cfgs:
        for o in origins:
            out=ROOT/'runs/forecasts'/cfg['name']/f'{o}.json'
            if out.exists():
                m=read(out);assert m['protocol_sha256']==c.sha(ROOT/'protocol.json') and m['source_registration_sha256']==c.sha(ROOT/'source_registration.json') and m['sha256']==c.sha(out.with_suffix('.npy'))
                assert m['native_sha256']==c.sha(P/m['native_path'])
                if o!=origins[0]:continue
            x,last,scale=inputs(data.values,o,cfg);changed=data.values.copy();changed[o:]=1e12
            xx,ll,ss=inputs(changed,o,cfg);assert np.array_equal(x,xx) and np.array_equal(last,ll) and np.array_equal(scale,ss)
            raw,stats=forward(model,x);point=restore(raw[:,4].T.astype(np.float64),last,scale,cfg['transform'])
            if out.exists():
                assert np.array_equal(raw,np.load(P/m['native_path'],allow_pickle=False)) and np.array_equal(point,np.load(out.with_suffix('.npy'),allow_pickle=False))
            else:save(o,cfg,raw,point,x,stats)
            if o==origins[0]:
                again,_=forward(model,xx);rebuild=restore(again[:,4].T.astype(np.float64),ll,ss,cfg['transform'])
                assert np.array_equal(raw,again) and np.array_equal(point,rebuild)
                checks.append(dict(config=cfg['name'],origin=o,future_mutation_max_error=0.,step289_max_error=0.))
            print('DIFFERENCE_FORECAST',cfg['name'],o,stats,flush=True)
    # Identical zero-innovation control for all three transforms, deliberately one control expert.
    for o in origins:
        path=ROOT/'runs/forecasts/seasonal_zero'/f'{o}.npy'
        if not path.exists():
            point=np.concatenate([data.values[o-288:o],data.values[o-288:o-287]],axis=0)
            path.parent.mkdir(parents=True,exist_ok=True);np.save(path,point)
            write(path.with_suffix('.json'),dict(origin=o,sha256=c.sha(path),protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json'),prefix_mutation=True,deterministic_control=True))
    del model;gc.collect();torch.cuda.empty_cache()
    if cfgs:
        model=Toto2Model.from_pretrained(checkpoint,local_files_only=True,token=False).to('cuda').eval()
        for cfg in cfgs:
            o=origins[0];raw,_=forward(model,inputs(data.values,o,cfg)[0]);old=np.load(ROOT/'runs/native'/cfg['name']/f'{o}.npy',allow_pickle=False)
            assert np.array_equal(raw,old)
        del model;torch.cuda.empty_cache()
    write(ROOT/f'runs/model_verification_{stage}.json',dict(passed=True,checks=checks,reload_configs=[v['name'] for v in cfgs],reload_max_error=0.,protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json')))
    print('DIFFERENCE_DONE',stage,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['dev','confirmation']);a=ap.parse_args();run(a.stage)
