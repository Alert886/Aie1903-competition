"""Toto-2 1B: fixed zero-shot DEV matrix; never uses future targets."""
from pathlib import Path
import os,sys,json,time,argparse,importlib.util,importlib.metadata as metadata
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'innovation_20261018'))
import common as c
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):c.write_json(p,x)
def configurations():
    return [dict(name=f'{t}_{g}_c{n}',transform=t,group=g,context=n) for t in ['raw','asinh'] for g in ['uni','joint'] for n in [288,576,1152]]
def register():
    assert not (ROOT/'protocol_v2.json').exists()
    write(ROOT/'protocol_v2.json',dict(data=c.Data().fingerprint,source_sha256=c.sha(__file__),common_sha256=c.sha(ROOT.parent/'innovation_20261018/common.py'),
        metric_sha256=c.sha(ROOT.parent/'lstm_scratch/lstm_lab/core.py'), configs=configurations(),quantiles=[.3,.4,.5],dev=c.DEV,conf=c.CONF,
        baseline=str(c.BASE.relative_to(ROOT.parent)),baseline_sha256={str(o):c.sha(c.BASE/f'{o}.npy') for o in c.ALL+[1728]},
        checkpoint=dict(repository='Datadog/Toto-2.0-1B',revision='1604e1a5242884fb9848f88c4ced14f4dc62d9d3',
            files={'config.json':'c8aa025e7155b78e01e257f79ec1cf610205b720007bc7369f7fc6acf2328eed','model.safetensors':'eabb9dfae622fdb2f19744a46f1e9c4e5ed6ee0d3c6cba7c227865d39974658f'}),
        runtime=dict(package='toto-2==2.0.0',batch_size=8,dtype='float32',decode_block_size=None,has_missing_values=False,seed=42,context_alignment='drop oldest visible points to multiple of 32'),
        previous_protocol_sha256=c.sha(ROOT/'protocol.json'), amendment='Input shape compatibility fix before DEV scoring; original forecasts preserved', note='No CONF until separate joint ensemble freeze; historical data already reused, not blind validation.'))
    print('REGISTERED',c.sha(ROOT/'protocol_v2.json'),flush=True)
def guard(checkpoint=True):
    p=read(ROOT/'protocol_v2.json');assert p['source_sha256']==c.sha(__file__)
    assert p['common_sha256']==c.sha(ROOT.parent/'innovation_20261018/common.py')
    assert p['metric_sha256']==c.sha(ROOT.parent/'lstm_scratch/lstm_lab/core.py')
    assert p['data']==c.Data().fingerprint
    for o,h in p['baseline_sha256'].items():assert h==c.sha(c.BASE/f'{o}.npy')
    if checkpoint:
        for n,h in p['checkpoint']['files'].items():assert h==c.sha(ROOT/'checkpoint'/n)
    return p
def inputs(values,origin,cfg):
    past=values[:origin].copy();scale=np.maximum(past.mean(0),1.)
    x=past[-cfg['context']:]
    # Toto patches require an exact multiple of 32. Drop only oldest visible points.
    x=x[-(len(x)//32)*32:]
    if cfg['transform']=='asinh':x=np.arcsinh(x/scale)
    return x.T.astype(np.float32),scale
def forecast(model,o,cfg):
    import torch
    d=c.Data();x,scale=inputs(d.values,o,cfg)
    altered=d.values.copy();altered[o:]=1e12
    changed=inputs(altered,o,cfg)
    assert np.array_equal(x,changed[0]) and np.array_equal(scale,changed[1])
    parts=[];torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic()
    with torch.inference_mode():
        if cfg['group']=='joint':batches=[torch.as_tensor(x[None],device='cuda')]
        else:batches=[torch.as_tensor(x[j:j+8,None],device='cuda') for j in range(0,217,8)]
        for target in batches:
            pred=model.forecast(dict(target=target,target_mask=torch.ones_like(target,dtype=torch.bool),
                series_ids=torch.zeros(target.shape[:2],dtype=torch.long,device='cuda')),horizon=289,decode_block_size=None,has_missing_values=False)
            a=pred.float().cpu().numpy();assert a.shape==(9,target.shape[0],target.shape[1],289)
            parts.append(a.transpose(1,2,0,3).reshape(-1,9,289))
    torch.cuda.synchronize();elapsed=time.monotonic()-t
    raw=np.concatenate(parts).astype(np.float64);assert raw.shape==(217,9,289) and np.isfinite(raw).all()
    if cfg['transform']=='asinh':raw=np.sinh(np.clip(raw,-30,30))*scale[:,None,None]
    raw=np.maximum(raw,0);folder=ROOT/'runs_v2/forecasts'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/f'{o}.npy',raw)
    write(folder/f'{o}.json',dict(origin=o,config=cfg,quantiles=[.1,.2,.3,.4,.5,.6,.7,.8,.9],
        inference_seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),parameters=sum(v.numel() for v in model.parameters()),
        sha256=c.sha(folder/f'{o}.npy'),protocol_sha256=c.sha(ROOT/'protocol_v2.json'),prefix_mutation=True))
    print('FORECAST',cfg['name'],o,round(elapsed,3),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','dev','smoke']);args=p.parse_args()
    if args.mode=='register':return register()
    protocol=guard()
    import torch
    from toto2 import Toto2Model
    torch.manual_seed(42);torch.set_num_threads(4)
    model=Toto2Model.from_pretrained(ROOT/'checkpoint',local_files_only=True,token=False).to('cuda').eval()
    write(ROOT/'environment_v2.json',dict(versions={n:metadata.version(n) for n in ['torch','toto-2','numpy','pandas','scipy','dd-unit-scaling','gluonts']},
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),parameters=sum(v.numel() for v in model.parameters())))
    configs=protocol['configs'] if args.mode=='dev' else protocol['configs'][:1]
    origins=c.DEV if args.mode=='dev' else [720]
    for cfg in configs:
        for o in origins:
            f=ROOT/'runs_v2/forecasts'/cfg['name']/f'{o}.json'
            if f.exists():
                info=read(f);assert info['protocol_sha256']==c.sha(ROOT/'protocol_v2.json') and info['sha256']==c.sha(f.with_suffix('.npy'));continue
            forecast(model,o,cfg)
    print('DONE',args.mode,flush=True)
if __name__=='__main__':main()
