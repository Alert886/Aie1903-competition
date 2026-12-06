import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('DO_NOT_TRACK','1')
import json,time,hashlib,importlib,importlib.metadata,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from chronos import Chronos2Pipeline
from chronos.chronos2.preprocess import from_list_of_dicts
HERE=Path(__file__).resolve().parent
WEIGHTS=Path('/root/aie1903/aggregate_gls_20261111/weights')
LEVELS=np.array([.01,*[i/20 for i in range(1,20)],.99])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def infer(model,history,times,future,n,o):
    dates=pd.to_datetime(times);fd=pd.to_datetime(future)
    phi=2*np.pi*np.asarray(dates.hour*60+dates.minute)/1440;fp=2*np.pi*np.asarray(fd.hour*60+fd.minute)/1440
    tasks=[dict(target=history[:,:n].T.astype(np.float32),
        past_covariates={'sin_tod':np.sin(phi).astype(np.float32),'cos_tod':np.cos(phi).astype(np.float32)},
        future_covariates={'sin_tod':np.sin(fp).astype(np.float32),'cos_tod':np.cos(fp).astype(np.float32)})]
    prepared=from_list_of_dicts(tasks,prediction_length=289);assert len(prepared)==1;item=prepared[0]
    assert item['n_targets']==n and item['n_covariates']==2 and item['n_future_covariates']==2
    assert item['context'].shape==(n+2,len(history)) and item['future_covariates'].shape==(n+2,289)
    assert torch.isnan(item['future_covariates'][:n]).all() and torch.isfinite(item['future_covariates'][n:]).all()
    np.savez_compressed(HERE/'trained'/f'{o}_{n}_prepared.npz',context=item['context'].numpy(),future_covariates=item['future_covariates'].numpy())
    calls=[]
    def capture(module,args,kwargs):
        ids=kwargs['group_ids'];unique,counts=torch.unique(ids,return_counts=True)
        assert (counts==n+2).all(),(n,counts.tolist())
        calls.append({'variates':int(ids.numel()),'group_ids':unique.cpu().tolist(),'group_counts':counts.cpu().tolist()})
    def finite(module,args,output):
        assert torch.isfinite(output.quantile_preds).all(),'NonfiniteChronosbeforepipeline'
    before=model.model.register_forward_pre_hook(capture,with_kwargs=True);after=model.model.register_forward_hook(finite)
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    try:
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):pred=model.predict(prepared,prediction_length=289,context_length=2048,batch_size=32,cross_learning=False)
    finally:before.remove();after.remove()
    assert len(pred)==1 and pred[0].shape==(n,21,289) and calls and calls[0]['group_counts']==[n+2]
    raw=pred[0].detach().cpu().numpy().transpose(1,2,0);assert np.isfinite(raw).all()
    path=HERE/'trained'/f'{o}_{n}.npz';np.savez_compressed(path,raw_quantiles=raw,levels=LEVELS,future_timestamps=future)
    write(path.with_suffix('.json'),{'origin':o,'target_count':n,'effective_group_size':n+2,'actual_forward_calls':calls,
        'output_sha256':sha(path),'input_sha256':sha(HERE/'inputs'/f'{o}.npz'),'raw_negative_values':int((raw<0).sum()),
        'raw_out_of_order_pairs':int((np.diff(raw,axis=0)<0).sum()),'peak_gpu_bytes':torch.cuda.max_memory_allocated(),
        'seconds':time.perf_counter()-start,'frozen_weights':True,'future_target_truth_used':False})
    print('TRUE_JOINT_COMPLETE',o,n,'seconds',round(time.perf_counter()-start,2),'groups',calls,flush=True)

def main():
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert importlib.metadata.version('chronos-forecasting')=='2.3.2' and importlib.metadata.version('transformers')=='4.57.6'
    assert sha(WEIGHTS/'model.safetensors')=='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
    out=HERE/'trained';out.mkdir(exist_ok=True);records={}
    for name,digest in read(HERE/'source_reference.json').items():
        source=Path(importlib.import_module(name).__file__);assert sha(source)==digest;records[name]={'path':str(source),'sha256':sha(source)}
    write(out/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,
        'chronos':importlib.metadata.version('chronos-forecasting'),'transformers':importlib.metadata.version('transformers'),
        'gpu':torch.cuda.get_device_name(0),'sources':records,'checkpoint_sha256':sha(WEIGHTS/'model.safetensors'),'script_sha256':sha(__file__)})
    model=Chronos2Pipeline.from_pretrained(str(WEIGHTS),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
    model.model.eval()
    for p in model.model.parameters():p.requires_grad_(False)
    np.testing.assert_allclose(model.quantiles,LEVELS,atol=1e-12)
    for o in (861,1150):
        path=HERE/'inputs'/f'{o}.npz';meta=read(path.with_suffix('.json'))
        assert sha(path)==meta['input_sha256'] and sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
        assert not meta['future_truth_present'] and meta['no_new_sunday_access'] and meta['max_observation_original']==o-1
        with np.load(path,allow_pickle=False) as f:history=f['history'].copy();times=f['timestamps'].copy();future=f['future_timestamps'].copy()
        assert history.shape==(o-290,217)
        for n in (30,217):
            if (out/f'{o}_{n}.npz').exists():raise FileExistsError('Alreadyattempted')
            infer(model,history,times,future,n,o)
    assert all(not p.requires_grad and p.grad is None for p in model.model.parameters())
    write(HERE/'TERMINAL.json',{'status':'complete','new_model_training':False,'true_joint_paths':4,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
