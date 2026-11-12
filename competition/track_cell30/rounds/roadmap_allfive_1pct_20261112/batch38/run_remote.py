"""One public-corpus-only native-quantile domain adapter, screened before privateFIT."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('WANDB_MODE','disabled')
import json,random,time,sys,importlib,importlib.metadata,platform
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from accelerate.utils import extract_model_from_parallel
from peft import PeftModel
from chronos import Chronos2Pipeline
from chronos.chronos2.dataset import Chronos2Dataset,DatasetMode
import chronos.chronos2.pipeline as pipeline_module
import lora_core34 as core
HERE=Path(__file__).resolve().parent
sha=core.sha;read=core.read;write=core.write;free=core.free;LEVELS=core.LEVELS
def load(path):return Chronos2Pipeline.from_pretrained(str(path),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
def canonical(pipe):
    model=extract_model_from_parallel(pipe.model,keep_fp32_wrapper=False)
    if isinstance(model,PeftModel):model=model.merge_and_unload()
    pipe.model=model;pipe.model.eval()
    assert next(model.parameters()).dtype==torch.float32
    return pipe
def fit(public,folder,steps):
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True);torch.manual_seed(1903);torch.cuda.manual_seed_all(1903);np.random.seed(1903);random.seed(1903)
    assert public.shape==(24192,144) and np.isfinite(public).all() and (public>=0).all()
    item={'context':torch.from_numpy(public.T.copy()),'future_covariates':torch.empty((144,0),dtype=torch.float32),
        'n_targets':144,'n_covariates':0,'n_future_covariates':0}
    base=load(core.WEIGHTS);old=pipeline_module.Chronos2Dataset;draws=[]
    class TracedDataset(Chronos2Dataset):
        def _construct_slice(self,input_idx):
            if self.mode!=DatasetMode.TRAIN:return super()._construct_slice(input_idx)
            shadow=np.random.RandomState();shadow.set_state(np.random.get_state())
            full=self.inputs[input_idx]['context'];cut=int(shadow.randint(self.min_past,full.shape[-1]-self.prediction_length+1))
            result=super()._construct_slice(input_idx);context,target,cov,nt=result
            assert nt==144 and cut>=576 and cut+289<=24192 and context.shape==(144,576)
            torch.testing.assert_close(context,full[:,cut-576:cut],rtol=0,atol=0)
            torch.testing.assert_close(target,full[:,cut:cut+289],rtol=0,atol=0)
            assert torch.isnan(cov).all()
            draws.append({'public_cut':cut,'public_context_last':cut-1,'public_label_last':cut+288,'private_labels':0})
            return result
    pipeline_module.Chronos2Dataset=TracedDataset;start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    try:
        with sdpa_kernel(SDPBackend.MATH):
            model=base.fit([item],prediction_length=289,finetune_mode='lora',lora_config=core.LORA,
                context_length=576,min_past=576,learning_rate=1e-5,num_steps=steps,batch_size=32,
                output_dir=folder/'trainer',callbacks=[core.Capture(folder,steps)],tf32=False,bf16=True,
                seed=1903,data_seed=1903,logging_steps=25 if steps>2 else 1,disable_tqdm=True,report_to='none',dataloader_num_workers=0,save_strategy='no')
    finally:pipeline_module.Chronos2Dataset=old
    adapter=folder/f'step_{steps}';assert (adapter/'adapter_model.safetensors').exists() and draws
    write(folder/'fit.json',{'steps':steps,'seed':1903,'group_targets':144,'known_covariates':0,'training_rows':24192,
        'maximum_actual_public_label':max(r['public_label_last'] for r in draws),'private_labels_used':False,
        'public_heldout_labels_used':False,'native_quantile_loss_only':True,'corpus_sha256':read(HERE/'PUBLIC_DATA_QUALITY.json')['corpus_sha256'],
        'draws':draws,'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),
        'adapter_sha256':sha(adapter/'adapter_model.safetensors')})
    del base;free();return model,adapter
def forecast(pipe,history,times=None,future=None):
    canonical(pipe);n=history.shape[1];h=history.T.astype(np.float32)
    if times is not None:
        h=np.concatenate([h,core.clock(times)],axis=0);nc=2
        cov=np.full((n+2,289),np.nan,np.float32);cov[n:]=core.clock(future)
    else:nc=0;cov=np.full((n,289),np.nan,np.float32)
    item={'context':torch.from_numpy(h),'future_covariates':torch.from_numpy(cov),'n_targets':n,'n_covariates':nc,'n_future_covariates':nc}
    calls=[]
    def trace(module,args,kwargs):
        ids=kwargs['group_ids'];_,counts=torch.unique(ids,return_counts=True)
        assert counts.tolist()==[n+nc]
        assert torch.isnan(kwargs['future_covariates'][:n]).all()
        calls.append({'group_counts':counts.cpu().tolist(),'finite_future_target_rows':0})
    hook=pipe.model.register_forward_pre_hook(trace,with_kwargs=True)
    try:
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):out=pipe.predict([item],prediction_length=289,context_length=2048,batch_size=32,cross_learning=False)
    finally:hook.remove()
    assert len(out)==1 and out[0].shape==(n,21,289) and len(calls)==1 and torch.isfinite(out[0]).all()
    return out[0].detach().float().cpu().numpy().transpose(1,2,0),calls
def public_risk(y,q):
    support=np.sort(np.maximum(q.astype(float),0),axis=0)
    mass=np.diff(np.r_[0,(LEVELS[:-1]+LEVELS[1:])/2,1])[:,None,None]
    median=support[10];mean=(mass*support).sum(0)
    return np.array([abs(y-median).mean(),np.square(y-mean).mean()])
def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert read(HERE/'SETUP_TERMINAL.json')['status']=='complete'
    assert sha(core.WEIGHTS/'model.safetensors')=='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
    assert sha(HERE/'lora_core34.py')==read(HERE/'CORE_REUSE.json')['copy_sha256']
    sources={}
    for name,digest in read(HERE/'source_reference.json').items():
        path=Path(importlib.import_module(name).__file__);assert sha(path)==digest;sources[name]={'path':str(path),'sha256':digest}
    quality=read(HERE/'PUBLIC_DATA_QUALITY.json');public_path=Path(quality['corpus_path']);assert sha(public_path)==quality['corpus_sha256']
    overlap=read(HERE/'VALIDATION_TARGET_CHECK.json')
    assert overlap['corpus_sha256']==quality['corpus_sha256'] and overlap['all_six_frozen_score_targets_disjoint_from_training_value_vectors']
    with np.load(public_path,allow_pickle=False) as f:series=f['series'];end=int(f['training_end']);origins=f['validation_origins']
    assert end==24192 and series.shape==(30240,144) and origins.tolist()==[end+w*2016+d for w in range(3) for d in (576,1440)]
    (HERE/'trained').mkdir(exist_ok=True)
    write(HERE/'trained/environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'chronos':importlib.metadata.version('chronos-forecasting'),'transformers':importlib.metadata.version('transformers'),'peft':importlib.metadata.version('peft'),
        'sources':sources,'worker_sha256':sha(__file__),'public_corpus_sha256':quality['corpus_sha256'],'private_observations_in_training':False})
    # Interface predictions only; all three raw fields are retained, no public/private loss scored here.
    model,adapter=fit(series[:end],HERE/'smoke',2);q0,_=forecast(model,series[:int(origins[0])]);del model;free()
    model=load(adapter);q1,_=forecast(model,series[:int(origins[0])]);del model;free()
    np.testing.assert_allclose(q0,q1,rtol=1e-5,atol=1)
    model=load(adapter);q2,_=forecast(model,series[:int(origins[0])]);del model;free()
    np.testing.assert_array_equal(q1,q2)
    np.savez_compressed(HERE/'smoke/replay_fields.npz',memory=q0,reload1=q1,reload2=q2)
    write(HERE/'smoke/SMOKE.json',{'status':'passed','memory_vs_reload_max_abs':float(np.max(abs(q0-q1))),
        'two_reloads_bitwise':True,'performance_labels_scored':False,'final_fresh_restart':True})
    model,adapter=fit(series[:end],HERE/'models/public_domain',300);del model;free()
    write(HERE/'trained/ADAPTER_FREEZE.json',{'adapter_path':str(adapter.relative_to(HERE)),'sha256':sha(adapter/'adapter_model.safetensors'),
        'steps':300,'public_heldout_scored_yet':False,'privateFIT_scored_yet':False})
    fields={};risks={'base':[],'domain':[]};trace={}
    for arm,path in (('base',core.WEIGHTS),('domain',adapter)):
        model=load(path)
        for o in origins:
            o=int(o);q,calls=forecast(model,series[:o]);fields[f'{arm}_{o}']=q;trace[f'{arm}_{o}']=calls
            risks[arm].append(public_risk(series[o:o+289].astype(float),q).tolist())
        del model;free()
    np.savez_compressed(HERE/'trained/public_forecasts.npz',**fields)
    base=np.array(risks['base']);domain=np.array(risks['domain'])
    bpool=base.mean(0);dpool=domain.mean(0);bpool[1]=np.sqrt(bpool[1]);dpool[1]=np.sqrt(dpool[1])
    gain=100*(1-dpool/bpool);per=100*(1-np.sqrt(domain/base));per[:,0]=100*(1-domain[:,0]/base[:,0])
    passed=bool(gain.min()>=-1e-10 and per.min()>=-1.)
    write(HERE/'trained/PUBLIC_SCREEN.json',{'passed':passed,'origins':origins.tolist(),'risks_mae_mse':risks,
        'pooled_base_mae_rmse':bpool.tolist(),'pooled_domain_mae_rmse':dpool.tolist(),'pooled_gain_pct':gain.tolist(),
        'perwindow_gain_pct':per.tolist(),'actual_group_traces':trace,'distinct_actions_for_MAE_RMSE':True,
        'public_holdout_not_foundation_blind_claim':True,'privateFIT_labels_scored':False})
    print('PUBLIC_SCREEN',passed,gain.tolist(),'worstwindow',float(per.min()),flush=True)
    if not passed:
        write(HERE/'TERMINAL.json',{'status':'complete','public_gate_pass':False,'public_domain300step_fits':1,
            'unscored2step_smoke':1,'privateFIT_built_or_scored':False,'official_submission':False});return
    model=load(adapter)
    for o in (861,1150):
        p=HERE/'inputs'/f'{o}.npz';meta=read(p.with_suffix('.json'))
        assert sha(p)==meta['input_sha256'] and sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
        assert not meta['future_truth_present'] and meta['no_new_sunday_access'] and meta['max_observation_original']==o-1
        with np.load(p,allow_pickle=False) as f:h=f['history'][:,:30];times=f['timestamps'];future=f['future_timestamps']
        q,calls=forecast(model,h,times,future);out=HERE/'trained'/f'{o}.npz'
        np.savez_compressed(out,raw_quantiles=q,levels=LEVELS,future_timestamps=future)
        write(out.with_suffix('.json'),{'origin':o,'output_sha256':sha(out),'input_sha256':meta['input_sha256'],
            'adapter_sha256':sha(adapter/'adapter_model.safetensors'),'actual_group_calls':calls,
            'new_private_training':False,'new_task_sunday_access':False,'future_target_truth_used':False})
        print('PRIVATE_DOMAIN_FORECAST_COMPLETE',o,flush=True)
    del model;free()
    write(HERE/'TERMINAL.json',{'status':'complete','public_gate_pass':True,'public_domain300step_fits':1,
        'unscored2step_smoke':1,'privateFIT_forecasts_built':True,'privateFIT_scored':False,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
