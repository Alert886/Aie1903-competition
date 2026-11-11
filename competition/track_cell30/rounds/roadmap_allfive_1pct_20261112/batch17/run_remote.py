"""Existing offline PFNv2 on fixed contexts; never opens any raw traffic CSV."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TABPFN_NO_BROWSER','1')
os.environ.setdefault('DO_NOT_TRACK','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc,json,time,hashlib,platform,importlib.metadata
from pathlib import Path
import numpy as np
import torch
from tabpfn import TabPFNRegressor
from torch.nn.attention import SDPBackend,sdpa_kernel

HERE=Path(__file__).resolve().parent
WEIGHT=Path('/root/aie1903/tabpfn2_20261111/weights/tabpfn-v2-regressor-v2_default.ckpt')
LEVELS=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])

def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert digest(WEIGHT)=='2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736'
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available();out=HERE/'trained_pfn';out.mkdir(exist_ok=True)
    write(out/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'tabpfn':importlib.metadata.version('tabpfn'),
       'gpu':torch.cuda.get_device_name(0),'checkpoint_sha256':digest(WEIGHT),'script_sha256':digest(Path(__file__))})
    for o in (861,1150):
        path=HERE/'inputs'/f'{o}.npz';meta=json.loads(path.with_suffix('.json').read_text());assert digest(path)==meta['packet_sha256']
        assert not meta['current_or_future_truth_present'] and not meta['sunday_labels'] and meta['max_label']<o
        assert meta['plan_sha256']==digest(HERE/'PREDECLARED.json')
        with np.load(path,allow_pickle=False) as bank:arrays={k:bank[k].copy() for k in bank.files}
        for dimension in (37,):
            destination=out/f'{o}_{dimension}.npz'
            if destination.exists():raise FileExistsError(destination)
            start=time.perf_counter();torch.manual_seed(1903);np.random.seed(1903);torch.cuda.reset_peak_memory_stats()
            model=TabPFNRegressor(model_path=WEIGHT,device='cuda',n_estimators=2,random_state=1903,fit_mode='fit_with_cache',inference_precision=torch.float32,
                enable_torch_compile=False,n_preprocessing_jobs=4,show_progress_bar=False)
            x=arrays[f'context{dimension}'];query=arrays[f'future{dimension}'].reshape(-1,dimension)
            chunks={'mean':[],'median':[],'quantiles':[]}
            print('FIT',o,dimension,x.shape,flush=True)
            with sdpa_kernel(SDPBackend.MATH):
                model.fit(x,arrays['context_target'])
                for begin in range(0,len(query),256):
                    result=model.predict(query[begin:begin+256],output_type='main',quantiles=LEVELS.tolist())
                    chunks['mean'].append(np.asarray(result['mean']));chunks['median'].append(np.asarray(result['median']));chunks['quantiles'].append(np.asarray(result['quantiles']))
                    if begin%2048==0:print('PREDICT',o,dimension,begin,'/',len(query),flush=True)
            mean=np.concatenate(chunks['mean']);median=np.concatenate(chunks['median']);quantiles=np.concatenate(chunks['quantiles'],axis=1)
            assert mean.shape==median.shape==(8670,) and quantiles.shape==(21,8670) and np.isfinite(quantiles).all()
            assert (np.diff(quantiles,axis=0)>=-1e-6).all()
            np.savez_compressed(destination,mean=mean,median=median,quantiles=quantiles,levels=LEVELS)
            write(destination.with_suffix('.json'),{'origin':o,'dimensions':dimension,'context_rows':len(x),'input_sha256':digest(path),'output_sha256':digest(destination),
                'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'future_truth_scored':False})
            print('FINISHED',o,dimension,round(time.perf_counter()-start,2),flush=True)
            del model;gc.collect();torch.cuda.empty_cache()
    write(HERE/'TERMINAL.json',{'status':'complete','two_membership_fits':True,'official_submission':False})
    print('TWO_MEMBERSHIP_FITS_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False})
        raise
