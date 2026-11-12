"""One frozen newly available PathFM asset; no model or sampler search."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,hashlib,time,importlib,importlib.metadata,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor/src'))
from pathfm import PathFMPipeline
from chronos.chronos2.preprocess import from_list_of_dicts
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def infer(model,history,times,future,o):
    dates=pd.to_datetime(times);fd=pd.to_datetime(future)
    phi=2*np.pi*np.asarray(dates.hour*60+dates.minute)/1440;fp=2*np.pi*np.asarray(fd.hour*60+fd.minute)/1440
    task={'target':history[:,:30].T.astype(np.float32),
        'past_covariates':{'sin_tod':np.sin(phi).astype(np.float32),'cos_tod':np.cos(phi).astype(np.float32)},
        'future_covariates':{'sin_tod':np.sin(fp).astype(np.float32),'cos_tod':np.cos(fp).astype(np.float32)}}
    prepared=from_list_of_dicts([task],prediction_length=289);assert len(prepared)==1;item=prepared[0]
    assert item['n_targets']==30 and item['n_covariates']==2 and item['n_future_covariates']==2
    assert item['context'].shape==(32,len(history)) and item['future_covariates'].shape==(32,289)
    assert torch.isnan(item['future_covariates'][:30]).all() and torch.isfinite(item['future_covariates'][30:]).all()
    np.savez_compressed(HERE/'trained'/f'{o}_prepared.npz',context=item['context'].numpy(),future_covariates=item['future_covariates'].numpy())
    calls=[];actual={};original=model.flow.prepare_static
    def traced(context,*args,**kwargs):
        ids=kwargs['group_ids'];unique,counts=torch.unique(ids,return_counts=True)
        assert counts.tolist()==[32] and context.shape[0]==32
        known=kwargs['future_covariates_mask'];values=kwargs['future_covariates']
        assert torch.count_nonzero(known[:30])==0 and torch.all(known[30:,:289]==1)
        calls.append({'rows':int(ids.numel()),'group_counts':counts.cpu().tolist(),'requested_horizon':int(kwargs['requested_horizon']),
            'context_length':context.shape[-1],'finite_known_target_future':int(torch.count_nonzero(known[:30]))})
        if not actual:
            actual.update(context=context.detach().cpu().numpy(),group_ids=ids.detach().cpu().numpy(),
                future_covariates=values.detach().cpu().numpy(),known_mask=known.detach().cpu().numpy())
        return original(context,*args,**kwargs)
    model.flow.prepare_static=traced;model.set_stream(o);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    try:
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            result=model.predict_samples(prepared,prediction_length=289,context_length=2048,batch_size=32,cross_learning=False)
    finally:model.flow.prepare_static=original
    assert len(result)==1 and result[0].shape==(30,128,289) and len(calls)==1 and torch.isfinite(result[0]).all()
    paths=result[0].detach().float().cpu().numpy().transpose(1,2,0)
    np.savez_compressed(HERE/'trained'/f'{o}_actual_model_input.npz',**actual)
    record={'actual_prepare_static_calls':calls,'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),
        'sampler_config':model.sampler_config(),'raw_negative_values':int((paths<0).sum()),'raw_shape':list(paths.shape)}
    return paths,record
def main():
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    plan=read(HERE/'PREDECLARED.json');assert read(HERE/'SETUP_TERMINAL.json')['status']=='complete'
    assert sha(HERE/'weights/model.safetensors')==plan['checkpoint']['sha256']
    sources={}
    for name,digest in read(HERE/'source_reference.json').items():
        path=Path(importlib.import_module(name).__file__);assert sha(path)==digest;sources[name]={'path':str(path),'sha256':digest}
    for rel,meta in read(HERE/'VENDOR_SOURCE.json')['files'].items():assert sha(HERE/rel)==meta['sha256']
    (HERE/'trained').mkdir(exist_ok=True)
    model=PathFMPipeline.from_pretrained(HERE/'weights',device='cuda',local_files_only=True,num_samples=128,steps=1,seed=42,amp=False)
    model.flow.eval()
    for p in model.flow.parameters():p.requires_grad_(False)
    assert not model.amp and model.num_samples==128 and model.model_prediction_length==480
    assert sum(p.numel() for p in model.flow.parameters())==294980129
    write(HERE/'trained/environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,
        'chronos':importlib.metadata.version('chronos-forecasting'),'transformers':importlib.metadata.version('transformers'),
        'sources':sources,'official_vendor_commit':read(HERE/'VENDOR_SOURCE.json')['commit'],'weight_sha256':sha(HERE/'weights/model.safetensors'),
        'gpu':torch.cuda.get_device_name(0),'amp':False,'parameters_frozen':True,'worker_sha256':sha(__file__),
        'dependency_versions_differ_from_upstream':True,'synthetic_API_probe_not_performance_evidence':True})
    for o in (861,1150):
        path=HERE/'inputs'/f'{o}.npz';meta=read(path.with_suffix('.json'))
        assert sha(path)==meta['input_sha256'] and sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
        assert not meta['future_truth_present'] and meta['no_new_sunday_access'] and meta['max_observation_original']==o-1
        with np.load(path,allow_pickle=False) as f:history=f['history'].copy();times=f['timestamps'].copy();future=f['future_timestamps'].copy()
        assert history.shape==(o-290,217)
        paths,record=infer(model,history,times,future,o)
        if o==861:
            duplicate,replay_record=infer(model,history,times,future,o)
            np.testing.assert_array_equal(paths,duplicate)
            write(HERE/'trained/REPLAY.json',{'status':'passed','same_stream_bitwise':True,'maximum_abs_difference':float(np.max(abs(paths-duplicate))),
                'performance_labels_scored':False,'saved_field_replay':True,'replay_trace':replay_record})
        out=HERE/'trained'/f'{o}.npz'
        if out.exists():raise FileExistsError(out)
        np.savez_compressed(out,raw_samples=paths,future_timestamps=future)
        write(out.with_suffix('.json'),{**record,'origin':o,'output_sha256':sha(out),'input_sha256':meta['input_sha256'],
            'new_model_training':False,'new_sunday_access':False,'future_target_truth_used':False,'native_full_horizon_no_rollout':True,
            'official_model_revision':plan['checkpoint']['revision'],'first30exacttarget':True})
        print('NATIVE_PATHS_COMPLETE',o,record,flush=True)
    assert all(not p.requires_grad and p.grad is None for p in model.flow.parameters())
    write(HERE/'TERMINAL.json',{'status':'complete','distinct_FIT_paths':2,'unscored_same_stream_replays':1,'new_training':False,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
