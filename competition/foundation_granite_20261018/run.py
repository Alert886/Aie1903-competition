"""Pinned Granite PatchTST-FM r2, fixed zero-shot matrix, prefix-only inputs."""
from pathlib import Path
import os,sys,json,time,argparse,importlib.metadata as metadata
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'innovation_20261018'))
import common as c
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):c.write_json(p,x)
def configurations():
    return [dict(name=f'{t}_uni_c{n}',transform=t,group='uni',context=n) for t in ['raw','asinh'] for n in [288,576,1152]]
def register():
    assert not (ROOT/'protocol.json').exists()
    write(ROOT/'protocol.json',dict(data=c.Data().fingerprint,source_sha256=c.sha(__file__),common_sha256=c.sha(ROOT.parent/'innovation_20261018/common.py'),
        metric_sha256=c.sha(ROOT.parent/'lstm_scratch/lstm_lab/core.py'),configs=configurations(),quantiles=[.3,.4,.5],dev=c.DEV,conf=c.CONF,
        baseline_sha256={str(o):c.sha(c.BASE/f'{o}.npy') for o in c.ALL+[1728]},
        checkpoint=dict(repository='ibm-granite/granite-timeseries-patchtst-fm-r2',revision='b125275f9204d37cbb81fe47b9cf5e08a521e829',
            files={'config.json':'e66341b9bfa9f61eb38c435ec7d7aec353fad68857ae93182698c387213d662d','model.safetensors':'32f7730abd711fecf5431ff0296e4d5939e876c9e8992168b5e539aa409cae6f'}),
        runtime=dict(package='granite-tsfm==0.3.10',batch_size=4,dtype='float32 weights; official bfloat16 autocast',seed=42),
        note='No CONF until joint freeze. Previously explored overlapping history, not blind validation.'))
    print('REGISTERED',c.sha(ROOT/'protocol.json'),flush=True)
def guard(checkpoint=True):
    p=read(ROOT/'protocol.json');assert p['source_sha256']==c.sha(__file__)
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
    if cfg['transform']=='asinh':x=np.arcsinh(x/scale)
    return x.T.astype(np.float32),scale
def forecast(model,o,cfg):
    import torch
    d=c.Data();x,scale=inputs(d.values,o,cfg)
    altered=d.values.copy();altered[o:]=1e12;changed=inputs(altered,o,cfg)
    assert np.array_equal(x,changed[0]) and np.array_equal(scale,changed[1])
    parts=[];torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic()
    with torch.inference_mode():
        for j in range(0,217,4):
            target=torch.as_tensor(x[j:j+4,:,None],device='cuda')
            pred=model(past_values=target,prediction_length=289,quantile_levels=[.3,.4,.5],return_dict=True)
            a=pred.quantile_outputs.float().cpu().numpy()
            assert a.shape==(len(target),3,289,1),a.shape
            parts.append(a[:,:,:,0])
    torch.cuda.synchronize();elapsed=time.monotonic()-t
    raw=np.concatenate(parts).astype(np.float64);assert raw.shape==(217,3,289) and np.isfinite(raw).all()
    if cfg['transform']=='asinh':raw=np.sinh(np.clip(raw,-30,30))*scale[:,None,None]
    raw=np.maximum(raw,0);folder=ROOT/'runs/forecasts'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/f'{o}.npy',raw)
    write(folder/f'{o}.json',dict(origin=o,config=cfg,quantiles=[.3,.4,.5],inference_seconds=elapsed,
        peak_bytes=torch.cuda.max_memory_allocated(),parameters=sum(v.numel() for v in model.parameters()),
        sha256=c.sha(folder/f'{o}.npy'),protocol_sha256=c.sha(ROOT/'protocol.json'),prefix_mutation=True))
    print('FORECAST',cfg['name'],o,round(elapsed,3),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','dev','smoke']);a=p.parse_args()
    if a.mode=='register':return register()
    protocol=guard()
    import torch
    from tsfm_public.models.patchtst_fm import PatchTSTFMForPrediction
    torch.manual_seed(42);torch.set_num_threads(4)
    model=PatchTSTFMForPrediction.from_pretrained(ROOT/'checkpoint',local_files_only=True,token=False).to('cuda').eval()
    write(ROOT/'environment.json',dict(versions={n:metadata.version(n) for n in ['torch','granite-tsfm','transformers','numpy','pandas','scipy']},
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),parameters=sum(v.numel() for v in model.parameters())))
    for cfg in protocol['configs'] if a.mode=='dev' else protocol['configs'][:1]:
        for o in c.DEV if a.mode=='dev' else [720]:
            f=ROOT/'runs/forecasts'/cfg['name']/f'{o}.json'
            if f.exists():
                info=read(f);assert info['protocol_sha256']==c.sha(ROOT/'protocol.json') and info['sha256']==c.sha(f.with_suffix('.npy'));continue
            forecast(model,o,cfg)
    print('DONE',a.mode,flush=True)
if __name__=='__main__':main()
