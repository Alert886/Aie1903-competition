import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('WANDB_MODE','disabled')
import json,random,time,gc,hashlib,importlib,importlib.metadata,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from accelerate.utils import extract_model_from_parallel
from peft import PeftModel
from chronos import Chronos2Pipeline
from chronos.chronos2.dataset import Chronos2Dataset,DatasetMode
import chronos.chronos2.pipeline as pipeline_module
import chronos.chronos2.trainer as trainer_module
import lora_core34 as core
HERE=Path(__file__).resolve().parent
WEIGHTS=core.WEIGHTS
LEVELS=core.LEVELS
sha=core.sha;read=core.read;write=core.write;free=core.free
def clock(times):return core.clock(times)

def episodes(data,arm):
    history=data['history'];ref=data['historical_source_reference'];age=data['historical_age'];first=int(data['timestamps'][0]);items=[]
    for i,(_,cut,_,length) in enumerate(data['cases']):
        ncut=int(cut)-290;dates=first+np.arange(ncut+289,dtype=np.int64)*300*10**9
        target=np.r_[history[:ncut],data['case_y'][i]]
        future_ref=data['case_prior'][i] if arm=='future_prior' else np.full((289,30),np.nan)
        references=np.r_[ref[:ncut],future_ref];ages=np.r_[age[:ncut],data['case_age'][i]]
        full=np.concatenate([target.T,references.T,ages[None],clock(dates)],axis=0).astype(np.float32)
        assert full.shape==(63,ncut+289) and np.isfinite(full[:30,:ncut]).all()
        assert np.isnan(full[:30,ncut+int(length):]).all()
        item={'context':torch.from_numpy(full),'future_covariates':torch.empty((63,0),dtype=torch.float32),
            'n_targets':30,'n_covariates':33,'n_future_covariates':33};items.append(item)
    return items

def fit(data,meta,arm,folder,steps):
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True);torch.manual_seed(1903);torch.cuda.manual_seed_all(1903);np.random.seed(1903);random.seed(1903)
    items=episodes(data,arm);np.savez_compressed(folder/'prepared.npz',**{f'case{i}_context':x['context'].numpy() for i,x in enumerate(items)})
    base=Chronos2Pipeline.from_pretrained(str(WEIGHTS),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
    old_trainer=trainer_module.Chronos2Trainer;old_dataset=pipeline_module.Chronos2Dataset;draws=[];records=[];callback=core.Capture(folder,steps)
    class RiskTrainer(old_trainer):
        def compute_loss(self,model,inputs,return_outputs=False,**kwargs):
            native,outputs=super().compute_loss(model,inputs,return_outputs=True,**kwargs)
            target=inputs['future_target'].float();assert target.shape==(63,289) and torch.isnan(target[30:]).all()
            aux,parts=core.auxiliary(outputs.quantile_preds[:,10,:289].float(),target,30,meta);loss=native+aux
            assert torch.isfinite(loss) and loss.requires_grad
            if self.state.global_step%25==0:
                row={'step':int(self.state.global_step),'native_quantile_loss':float(native.detach()),'auxiliary_loss':float(aux.detach()),
                    'target_risk_terms':parts['target'].detach().cpu().tolist()};records.append(row);print('CONDITIONED_LORA',arm,row,flush=True)
            outputs.loss=loss;return (loss,outputs) if return_outputs else loss
    class FixedCutDataset(Chronos2Dataset):
        def _construct_slice(self,input_idx):
            if self.mode!=DatasetMode.TRAIN:return super()._construct_slice(input_idx)
            mode=self.mode;self.mode=DatasetMode.VALIDATION
            try:result=super()._construct_slice(input_idx)
            finally:self.mode=mode
            context,target,cov,nt=result;source,cut,end,length=map(int,data['cases'][input_idx]);ncut=cut-290;full=self.inputs[input_idx]['context']
            assert nt==30 and full.shape==(63,ncut+289) and context.shape[0]==63
            torch.testing.assert_close(context,full[:,max(0,ncut-self.context_length):ncut],rtol=0,atol=0,equal_nan=True)
            torch.testing.assert_close(target[:30],torch.tensor(data['case_y'][input_idx].T,dtype=torch.float32),rtol=0,atol=0,equal_nan=True)
            assert torch.isnan(target[30:]).all() and torch.isnan(cov[:30]).all()
            torch.testing.assert_close(cov[30:],full[30:,ncut:ncut+289],rtol=0,atol=0,equal_nan=True)
            assert int(data['case_label_rows'][input_idx].max())<meta['origin'] and source<=cut and end<=meta['origin']
            draws.append({'case_index':int(input_idx),'prior_source_origin':source,'cut_original':cut,'context_last_original':cut-1,
                'maximum_actual_training_label_original':end-1,'nominal_unmasked_horizon_end':cut+288,'valid_target_steps':length})
            return result
    trainer_module.Chronos2Trainer=RiskTrainer;pipeline_module.Chronos2Dataset=FixedCutDataset;start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    try:
        with sdpa_kernel(SDPBackend.MATH):
            fitted=base.fit(items,prediction_length=289,finetune_mode='lora',lora_config=core.LORA,context_length=576,min_past=144,
                learning_rate=1e-5,num_steps=steps,batch_size=32,output_dir=folder/'trainer',callbacks=[callback],tf32=False,bf16=True,
                seed=1903,data_seed=1903,logging_steps=25 if steps>2 else 1,disable_tqdm=True,report_to='none',dataloader_num_workers=0,save_strategy='no')
    finally:trainer_module.Chronos2Trainer=old_trainer;pipeline_module.Chronos2Dataset=old_dataset
    assert records and draws;adapter=folder/f'step_{steps}';assert (adapter/'adapter_model.safetensors').exists()
    write(folder/'fit.json',{'steps':steps,'arm':arm,'seed':1903,'actual_group_variates':63,'episode_count':len(items),'draws':draws,'risk_log':records,
        'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'adapter_sha256':sha(adapter/'adapter_model.safetensors'),
        'fixed_cut_only':True,'future_targets_not_in_context_or_covariates':True,'norms_from_allowed_prefix':meta['target_normalizers']})
    del base;free();return fitted,adapter

def forecast(model,data,arm,prior=None):
    canonical=extract_model_from_parallel(model.model,keep_fp32_wrapper=False)
    if isinstance(canonical,PeftModel):canonical=canonical.merge_and_unload()
    model.model=canonical;model.model.eval();assert next(model.model.parameters()).dtype==torch.float32
    history=data['history'];ref=data['historical_source_reference'];age=data['historical_age'];p=data['query_prior'] if prior is None else prior
    context=np.concatenate([history.T,ref.T,age[None],clock(data['timestamps'])],axis=0).astype(np.float32)
    cov=np.full((63,289),np.nan,np.float32);cov[60]=np.arange(289);cov[61:]=clock(data['future_timestamps'])
    if arm=='future_prior':cov[30:60]=p.T.astype(np.float32)
    assert np.isnan(cov[:30]).all()
    item={'context':torch.from_numpy(context),'future_covariates':torch.from_numpy(cov),'n_targets':30,'n_covariates':33,'n_future_covariates':33}
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):out=model.predict([item],prediction_length=289,context_length=2048,batch_size=32,cross_learning=False)
    assert len(out)==1 and out[0].shape==(30,21,289)
    q=out[0].detach().float().cpu().numpy().transpose(1,2,0);assert np.isfinite(q).all();return q

def packet(o):
    p=HERE/'inputs'/f'{o}.npz';meta=read(p.with_suffix('.json'))
    assert sha(p)==meta['input_sha256'] and sha(HERE/'PREDECLARED.json')==meta['plan_sha256'] and sha(HERE/'lora_core34.py')==meta['core_sha256']
    assert not meta['current_forecast_truth_present'] and meta['no_new_sunday_access'] and meta['max_observation_original']==o-1
    with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files},meta

def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert sha(WEIGHTS/'model.safetensors')=='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
    for name,digest in read(HERE/'source_reference.json').items():assert sha(importlib.import_module(name).__file__)==digest
    (HERE/'trained').mkdir(exist_ok=True);write(HERE/'trained/environment.json',{'python':platform.python_version(),'torch':torch.__version__,
        'numpy':np.__version__,'chronos':importlib.metadata.version('chronos-forecasting'),'transformers':importlib.metadata.version('transformers'),
        'peft':importlib.metadata.version('peft'),'core_source_sha256':sha(HERE/'lora_core34.py'),'script_sha256':sha(__file__)})
    data,meta=packet(861);model,adapter=fit(data,meta,'future_prior',HERE/'smoke',2);a=forecast(model,data,'future_prior');del model;free()
    model=Chronos2Pipeline.from_pretrained(str(adapter),device_map='cuda',local_files_only=True,torch_dtype=torch.float32);b=forecast(model,data,'future_prior');del model;free()
    np.testing.assert_allclose(a,b,rtol=1e-5,atol=1)
    model=Chronos2Pipeline.from_pretrained(str(adapter),device_map='cuda',local_files_only=True,torch_dtype=torch.float32);c=forecast(model,data,'future_prior');del model;free()
    np.testing.assert_array_equal(b,c);write(HERE/'smoke/SMOKE.json',{'status':'passed','two_reloads_bitwise':True,'canonical_memory_vs_reload_max_abs':float(np.max(abs(a-b))),
        'external_FIT_truth_scored':False,'final_models_fresh_restart':True})
    for o in (861,1150):
        data,meta=packet(o)
        for arm in ('unknown_future','future_prior'):
            model,adapter=fit(data,meta,arm,HERE/'models'/str(o)/arm,300);del model;free()
            model=Chronos2Pipeline.from_pretrained(str(adapter),device_map='cuda',local_files_only=True,torch_dtype=torch.float32);q=forecast(model,data,arm);del model;free()
            path=HERE/'trained'/f'{o}_{arm}.npz';np.savez_compressed(path,raw_quantiles=q,levels=LEVELS,future_timestamps=data['future_timestamps'])
            write(path.with_suffix('.json'),{'origin':o,'arm':arm,'steps':300,'seed':1903,'input_sha256':meta['input_sha256'],'output_sha256':sha(path),
                'adapter_path':str(adapter.relative_to(HERE)),'adapter_sha256':sha(adapter/'adapter_model.safetensors'),
                'only_LoRA_trained':True,'new_sunday_access':False,'current_forecast_truth_used':False,
                'raw_negative_values':int((q<0).sum()),'raw_out_of_order_pairs':int((np.diff(q,axis=0)<0).sum())})
            print('CONDITIONED_FINAL_COMPLETE',o,arm,flush=True)
    write(HERE/'TERMINAL.json',{'status':'complete','final300_step_LoRA_fits':4,'unscored2step_smoke':1,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
