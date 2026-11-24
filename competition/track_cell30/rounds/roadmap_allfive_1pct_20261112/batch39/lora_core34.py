"""Weekday-only Chronos attention adapters; one fixed300-step recipe."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('WANDB_MODE','disabled');os.environ.setdefault('OMP_NUM_THREADS','4')
import json,time,hashlib,random,gc,importlib,importlib.metadata,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from transformers import TrainerCallback
from accelerate.utils import extract_model_from_parallel
from peft import PeftModel
from safetensors.torch import load_file
from chronos import Chronos2Pipeline
from chronos.chronos2.preprocess import from_list_of_dicts
import chronos.chronos2.pipeline as pipeline_module
import chronos.chronos2.trainer as trainer_module
from chronos.chronos2.dataset import Chronos2Dataset,DatasetMode
HERE=Path(__file__).resolve().parent
WEIGHTS=Path('/root/aie1903/aggregate_gls_20261111/weights')
LEVELS=np.array([.01,*[i/20 for i in range(1,20)],.99])
LORA={'r':8,'lora_alpha':16,'target_modules':['self_attention.q','self_attention.v','self_attention.k','self_attention.o','output_patch_embedding.output_layer']}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def free():gc.collect();torch.cuda.empty_cache()

def risk_terms(pred,target,norms):
    mask=torch.isfinite(target);p=pred[mask].clamp_min(1);y=target[mask];e=p-y;absolute=torch.sqrt(e*e+1)
    parts=[absolute.mean(),torch.sqrt(torch.mean(e*e)+1)]
    for threshold in (0,3e5,1e6):
        valid=y>0 if threshold==0 else y>=threshold
        parts.append((absolute[valid]/y[valid]).mean() if bool(valid.any()) else p.sum()*0)
    return torch.stack(parts)/torch.as_tensor(norms,device=p.device,dtype=p.dtype)

def auxiliary(pred,target,n,norms):
    a=risk_terms(pred[:30],target[:30],norms['target_normalizers'])
    if n==30:return a.mean(),{'target':a}
    b=risk_terms(pred[30:n],target[30:n],norms['aux_normalizers']);return .5*a.mean()+.5*b.mean(),{'target':a,'aux':b}

def gradient_check():
    rng=np.random.default_rng(1903);y=np.exp(rng.normal(np.log(8e5),1,(219,17)));y[-2:]=np.nan
    p=np.nan_to_num(y,nan=5e5)*rng.uniform(.7,1.3,y.shape);norm={'target_normalizers':[4e5,8e5,.3,.3,.25],'aux_normalizers':[6e5,1e6,.5,.4,.3]}
    pt=torch.tensor(p,requires_grad=True);yt=torch.tensor(y);loss,_=auxiliary(pt,yt,217,norm);loss.backward();errors=[]
    for i,j in ((0,0),(15,3),(30,7),(160,9),(218,4)):
        delta=np.zeros_like(p);delta[i,j]=1
        a=auxiliary(torch.tensor(p+delta),yt,217,norm)[0];b=auxiliary(torch.tensor(p-delta),yt,217,norm)[0]
        errors.append(abs(float((a-b)/2)-float(pt.grad[i,j])))
    assert max(errors)<1e-9 and torch.count_nonzero(pt.grad[-2:])==0
    write(HERE/'preflight.json',{'balanced_auxiliary_finite_difference_max_error':max(errors),'masked_clock_target_gradients_zero':True,
        'synthetic_fixture_used_only_for_gradient_test':True,'native_quantile_loss_not_reweighted':True})

def clock(times):
    dates=pd.to_datetime(times);phase=2*np.pi*np.asarray(dates.hour*60+dates.minute)/1440
    return np.stack([np.sin(phase),np.cos(phase)]).astype(np.float32)

def prepared(history,times,n,future=None):
    cov=clock(times);task={'target':history[:,:n].T.astype(np.float32),
        'past_covariates':{'sin_tod':cov[0],'cos_tod':cov[1]}}
    if future is not None:
        fc=clock(future);task['future_covariates']={'sin_tod':fc[0],'cos_tod':fc[1]}
        items=from_list_of_dicts([task],prediction_length=289)
    else:items=from_list_of_dicts([task],prediction_length=289,known_covariates_names=['sin_tod','cos_tod'])
    assert len(items)==1 and items[0]['n_targets']==n and items[0]['n_covariates']==2 and items[0]['n_future_covariates']==2
    assert items[0]['context'].shape==(n+2,len(history))
    return items

class Capture(TrainerCallback):
    def __init__(self,folder,steps):self.folder=folder;self.steps=steps;self.logs=[]
    def on_train_begin(self,args,state,control,model=None,**kwargs):
        params=[(name,p.numel()) for name,p in model.named_parameters() if p.requires_grad];total=sum(p.numel() for p in model.parameters())
        assert params and all('lora_' in name for name,_ in params) and sum(v for _,v in params)/total<.02
        write(self.folder/'trainable_parameters.json',{'trainable':sum(v for _,v in params),'total':total,'names':[n for n,_ in params],'base_weights_frozen':True})
    def on_log(self,args,state,control,logs=None,**kwargs):
        if logs:
            for key in ('loss','grad_norm'):
                if key in logs:assert np.isfinite(logs[key]),logs
            self.logs.append({'step':int(state.global_step),**logs});write(self.folder/'training_log.json',self.logs)
    def on_step_end(self,args,state,control,model=None,**kwargs):
        if state.global_step==self.steps:
            model.peft_config['default'].base_model_name_or_path=str(WEIGHTS);dest=self.folder/f'step_{self.steps}';model.save_pretrained(dest,safe_serialization=True)
            print('LORA_SAVED',str(dest),flush=True)

def fit(history,times,n,norms,folder,steps):
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True);torch.manual_seed(1903);torch.cuda.manual_seed_all(1903);np.random.seed(1903);random.seed(1903)
    items=prepared(history,times,n);item=items[0]
    np.savez_compressed(folder/'prepared.npz',context=item['context'].numpy(),future_covariates=item['future_covariates'].numpy())
    base=Chronos2Pipeline.from_pretrained(str(WEIGHTS),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
    original_trainer=trainer_module.Chronos2Trainer;original_dataset=pipeline_module.Chronos2Dataset;records=[];draws=[];callback=Capture(folder,steps)
    class RiskTrainer(original_trainer):
        def compute_loss(self,model,inputs,return_outputs=False,**kwargs):
            native,outputs=super().compute_loss(model,inputs,return_outputs=True,**kwargs)
            target=inputs['future_target'].float();point=outputs.quantile_preds[:,10,:target.shape[-1]].float()
            assert target.shape[0]==n+2 and torch.isnan(target[n:]).all()
            aux,parts=auxiliary(point,target,n,norms);loss=native+aux
            assert torch.isfinite(loss) and loss.requires_grad
            if self.state.global_step%25==0:
                row={'step':int(self.state.global_step),'native_quantile_loss':float(native.detach()),'auxiliary_loss':float(aux.detach()),
                    **{k+'_risk_terms':v.detach().cpu().tolist() for k,v in parts.items()}}
                records.append(row);print('LORA_RISK',n,row,flush=True)
            outputs.loss=loss;return (loss,outputs) if return_outputs else loss
    class TracedDataset(Chronos2Dataset):
        def _construct_slice(self,input_idx):
            if self.mode!=DatasetMode.TRAIN:return super()._construct_slice(input_idx)
            shadow=np.random.RandomState();shadow.set_state(np.random.get_state());full=self.inputs[input_idx]['context'];cut=int(shadow.randint(self.min_past,full.shape[-1]-self.prediction_length+1))
            result=super()._construct_slice(input_idx);context,target,cov,targets=result
            assert targets==n and cut>=144 and cut+289<=len(history)
            torch.testing.assert_close(context,full[:,max(0,cut-self.context_length):cut],rtol=0,atol=0,equal_nan=True)
            torch.testing.assert_close(target[:n],full[:n,cut:cut+289],rtol=0,atol=0,equal_nan=True)
            assert torch.isnan(target[n:]).all() and torch.isnan(cov[:n]).all()
            draws.append({'cut_weekday':cut,'maximum_target_original':cut+288+290,'context_last_original':cut-1+290})
            return result
    trainer_module.Chronos2Trainer=RiskTrainer;pipeline_module.Chronos2Dataset=TracedDataset
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    try:
        with sdpa_kernel(SDPBackend.MATH):
            fitted=base.fit(items,prediction_length=289,finetune_mode='lora',lora_config=LORA,
                context_length=576,min_past=144,learning_rate=1e-5,num_steps=steps,batch_size=32,
                output_dir=folder/'trainer',callbacks=[callback],tf32=False,bf16=True,seed=1903,data_seed=1903,
                logging_steps=25 if steps>2 else 1,disable_tqdm=True,report_to='none',dataloader_num_workers=0,save_strategy='no')
    finally:trainer_module.Chronos2Trainer=original_trainer;pipeline_module.Chronos2Dataset=original_dataset
    assert records and draws and max(x['maximum_target_original'] for x in draws)<=len(history)+289
    adapter=folder/f'step_{steps}';assert (adapter/'adapter_model.safetensors').exists()
    write(folder/'fit.json',{'steps':steps,'target_count':n,'actual_variates_per_group':n+2,'same_steps_not_equal_compute':True,
        'seed':1903,'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'risk_log':records,'draws':draws,
        'adapter_sha256':sha(adapter/'adapter_model.safetensors'),'normalizers':norms,'native_quantile_loss_not_group_balanced':True,
        'base_checkpoint_unchanged_sha256':sha(WEIGHTS/'model.safetensors')})
    del base;free();return fitted,adapter

def forecast(model,history,times,future,n):
    canonical=extract_model_from_parallel(model.model,keep_fp32_wrapper=False)
    if isinstance(canonical,PeftModel):canonical=canonical.merge_and_unload()
    assert next(canonical.parameters()).dtype==torch.float32
    model.model=canonical
    model.model.eval();items=prepared(history,times,n,future);assert torch.isnan(items[0]['future_covariates'][:n]).all()
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):outputs=model.predict(items,prediction_length=289,context_length=2048,batch_size=32,cross_learning=False)
    assert len(outputs)==1 and outputs[0].shape==(n,21,289)
    q=outputs[0].detach().float().cpu().numpy().transpose(1,2,0);assert np.isfinite(q).all();return q

def packet(o):
    p=HERE/'inputs'/f'{o}.npz';meta=read(p.with_suffix('.json'))
    assert sha(p)==meta['input_sha256'] and sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
    assert not meta['current_forecast_truth_present'] and meta['no_new_sunday_access'] and meta['max_observation_original']==o-1
    with np.load(p,allow_pickle=False) as f:return f['history'].copy(),f['timestamps'].copy(),f['future_timestamps'].copy(),meta

def main():
    repair=read(HERE/'NUMERICAL_REPAIR.json')
    assert sha(__file__)==repair['corrected_worker_sha256'] and sha(HERE/'PREDECLARED.json')==repair['original_plan_sha256']
    for o,digest in repair['input_sha256'].items():assert sha(HERE/'inputs'/f'{o}.npz')==digest
    assert read(HERE/'SETUP_TERMINAL.json')['status']=='complete'
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert importlib.metadata.version('peft')=='0.21.2' and importlib.metadata.version('chronos-forecasting')=='2.3.2'
    assert sha(WEIGHTS/'model.safetensors')=='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
    sources={};directory=HERE/'trained/runtime_source';directory.mkdir(parents=True,exist_ok=True)
    refs=read(HERE/'source_reference.json')
    for name in [*refs,'chronos.chronos2.trainer','peft','peft.tuners.lora.layer']:
        source=Path(importlib.import_module(name).__file__);digest=sha(source)
        if name in refs:assert digest==refs[name]
        (directory/(name.replace('.','_')+'.py')).write_bytes(source.read_bytes());sources[name]={'path':str(source),'sha256':digest}
    write(HERE/'trained/environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'versions':{n:importlib.metadata.version(n) for n in ('chronos-forecasting','transformers','peft','accelerate')},
        'sources':sources,'script_sha256':sha(__file__),'gpu':torch.cuda.get_device_name(0)})
    gradient_check();h,t,f,meta=packet(861)
    smoke=HERE/'smoke';fitted,adapter=fit(h,t,217,meta,smoke,2)
    prior_adapter=HERE.parent/'smoke/step_2/adapter_model.safetensors'
    old_tensors=load_file(str(prior_adapter));new_tensors=load_file(str(adapter/'adapter_model.safetensors'))
    identical=bool(set(old_tensors)==set(new_tensors) and all(torch.equal(old_tensors[k],new_tensors[k]) for k in old_tensors))
    write(smoke/'LEARNING_IDENTITY.json',{'adapter_tensors_bitwise_identical_to_original_smoke':identical,'original_sha256':sha(prior_adapter),'new_sha256':sha(adapter/'adapter_model.safetensors')})
    assert identical,'Engineering repair must not alter the two-step learning recipe'
    a=forecast(fitted,h,t,f,217);del fitted;free()
    restored=Chronos2Pipeline.from_pretrained(str(adapter),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
    b=forecast(restored,h,t,f,217);np.testing.assert_allclose(a,b,rtol=1e-5,atol=1);del restored;free()
    restored=Chronos2Pipeline.from_pretrained(str(adapter),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
    c=forecast(restored,h,t,f,217);np.testing.assert_array_equal(b,c);del restored;free()
    write(smoke/'SMOKE.json',{'status':'passed','steps':2,'two_independent_reloads_bitwise_equal':True,
        'in_memory_vs_merged_reload_max_abs':float(np.max(abs(a-b))),'in_memory_vs_merged_tolerance':{'rtol':1e-5,'atol':1},
        'FIT_or_hidden_metrics_scored':False,'fresh_restart_for_final_models':True,'raw_prediction_shape':list(a.shape)})
    print('LORA_SMOKE_PASSED',flush=True)
    for o in (861,1150):
        h,t,f,meta=packet(o)
        for n,arm in ((30,'target30'),(217,'pooled217')):
            fitted,adapter=fit(h,t,n,meta,HERE/'models'/str(o)/arm,300);del fitted;free()
            model=Chronos2Pipeline.from_pretrained(str(adapter),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
            q=forecast(model,h,t,f,n);del model;free()
            dest=HERE/'trained'/f'{o}_{arm}.npz';np.savez_compressed(dest,raw_quantiles=q,levels=LEVELS,future_timestamps=f)
            write(dest.with_suffix('.json'),{'origin':o,'arm':arm,'target_count':n,'steps':300,'seed':1903,'input_sha256':meta['input_sha256'],
                'output_sha256':sha(dest),'adapter_path':str(adapter.relative_to(HERE)),'adapter_sha256':sha(adapter/'adapter_model.safetensors'),
                'no_current_forecast_truth_used':True,'no_new_sunday_access':True,'only_LoRA_trained':True,'raw_negative_values':int((q<0).sum()),
                'raw_out_of_order_pairs':int((np.diff(q,axis=0)<0).sum())})
            print('FINAL_LORA_COMPLETE',o,arm,flush=True)
    write(HERE/'TERMINAL.json',{'status':'complete','final300_step_LoRA_fits':4,'unscored2step_interface_smoke':1,
        'new_base_weight_training':False,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
