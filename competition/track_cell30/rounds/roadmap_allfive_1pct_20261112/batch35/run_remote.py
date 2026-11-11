import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json,hashlib,time,importlib,importlib.metadata,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from chronos import Chronos2Pipeline
HERE=Path(__file__).resolve().parent
WEIGHTS=Path('/root/aie1903/aggregate_gls_20261111/weights')
LEVELS=np.array([.01,*[i/20 for i in range(1,20)],.99])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def clock(times):
    d=pd.to_datetime(times);p=2*np.pi*np.asarray(d.hour*60+d.minute)/1440
    return np.stack([np.sin(p),np.cos(p)]).astype(np.float32)

def infer(model,history,reference_history,prior,times,future,arm,o):
    context=np.concatenate([history.T,reference_history.T,clock(times)],axis=0).astype(np.float32)
    cov=np.full((62,289),np.nan,np.float32);cov[60:]=clock(future)
    if arm=='future_prior':cov[30:60]=prior.T.astype(np.float32)
    assert context.shape==(62,o-290) and np.isfinite(context[:30]).all() and np.isnan(context[30:60,:46]).all()
    assert np.isnan(cov[:30]).all() and np.isfinite(cov[60:]).all()
    if arm=='future_prior':np.testing.assert_array_equal(cov[30:60],prior.T.astype(np.float32))
    else:assert np.isnan(cov[30:60]).all()
    item={'context':torch.from_numpy(context),'future_covariates':torch.from_numpy(cov),'n_targets':30,'n_covariates':32,'n_future_covariates':32}
    dest=HERE/'trained'/f'{o}_{arm}.npz'
    if dest.exists():raise FileExistsError(dest)
    np.savez_compressed(HERE/'trained'/f'{o}_{arm}_prepared.npz',context=context,future_covariates=cov)
    groups=[]
    def before(module,args,kwargs):
        unique,counts=torch.unique(kwargs['group_ids'],return_counts=True);assert counts.tolist()==[62]
        groups.append({'group_ids':unique.cpu().tolist(),'group_counts':counts.cpu().tolist()})
    def finite(module,args,output):assert torch.isfinite(output.quantile_preds).all(),'Nonfinitebeforepipeline'
    a=model.model.register_forward_pre_hook(before,with_kwargs=True);b=model.model.register_forward_hook(finite);start=time.perf_counter()
    try:
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):output=model.predict([item],prediction_length=289,context_length=2048,batch_size=32,cross_learning=False)
    finally:a.remove();b.remove()
    assert len(output)==1 and output[0].shape==(30,21,289)
    raw=output[0].detach().cpu().numpy().transpose(1,2,0);assert np.isfinite(raw).all()
    np.savez_compressed(dest,raw_quantiles=raw,levels=LEVELS,future_timestamps=future)
    write(dest.with_suffix('.json'),{'origin':o,'arm':arm,'output_sha256':sha(dest),'input_sha256':sha(HERE/'inputs'/f'{o}.npz'),
        'actual_groups':groups,'actual_finite_future_covariate_rows':int(np.isfinite(cov).any(1).sum()),
        'future_target_rows_all_missing':True,'future_reference_is_model_forecast':True,'new_model_training':False,
        'raw_negative_values':int((raw<0).sum()),'raw_out_of_order_pairs':int((np.diff(raw,axis=0)<0).sum()),'seconds':time.perf_counter()-start})
    print('FORECAST_PRIOR_CONDITIONING',o,arm,round(time.perf_counter()-start,3),flush=True)

def main():
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert importlib.metadata.version('chronos-forecasting')=='2.3.2' and importlib.metadata.version('transformers')=='4.57.6'
    assert sha(WEIGHTS/'model.safetensors')=='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
    for name,digest in read(HERE/'source_reference.json').items():assert sha(importlib.import_module(name).__file__)==digest
    (HERE/'trained').mkdir(exist_ok=True);write(HERE/'trained/environment.json',{'python':platform.python_version(),'torch':torch.__version__,
        'numpy':np.__version__,'pandas':pd.__version__,'chronos':importlib.metadata.version('chronos-forecasting'),
        'transformers':importlib.metadata.version('transformers'),'checkpoint_sha256':sha(WEIGHTS/'model.safetensors'),'script_sha256':sha(__file__)})
    model=Chronos2Pipeline.from_pretrained(str(WEIGHTS),device_map='cuda',local_files_only=True,torch_dtype=torch.float32);model.model.eval()
    for p in model.model.parameters():p.requires_grad_(False)
    for o in (861,1150):
        path=HERE/'inputs'/f'{o}.npz';meta=read(path.with_suffix('.json'));assert sha(path)==meta['input_sha256'] and sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
        assert not meta['current_or_future_truth_present'] and meta['no_new_sunday_access'] and meta['max_observation_original']==o-1
        with np.load(path,allow_pickle=False) as f:arrays={k:f[k].copy() for k in f.files}
        for arm in ('unknown_future','future_prior'):infer(model,arrays['history'],arrays['historical_source_reference'],arrays['reference_future'],arrays['timestamps'],arrays['future_timestamps'],arm,o)
    assert all(not p.requires_grad and p.grad is None for p in model.model.parameters())
    write(HERE/'TERMINAL.json',{'status':'complete','new_model_training':False,'frozen_predict_calls':4,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
