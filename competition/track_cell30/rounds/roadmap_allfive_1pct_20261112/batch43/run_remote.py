import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('WANDB_MODE','disabled')
import json,random,time,copy,importlib,importlib.metadata,platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend,sdpa_kernel
from accelerate.utils import extract_model_from_parallel
from peft import PeftModel,LoraConfig,get_peft_model
from transformers import TrainingArguments
from chronos import Chronos2Pipeline
from chronos.chronos2.model import Chronos2Model
from chronos.chronos2.dataset import Chronos2Dataset,DatasetMode
from chronos.chronos2.trainer import Chronos2Trainer
import lora_core34 as core
HERE=Path(__file__).resolve().parent
GENERAL=core.WEIGHTS
sha=core.sha;read=core.read;write=core.write;free=core.free
HEAD='risk_decision_head'
MASS=np.diff(np.r_[0,(core.LEVELS[:-1]+core.LEVELS[1:])/2,1])
def body(model):return model.get_base_model() if isinstance(model,PeftModel) else model
def head(model):
    h=getattr(body(model),HEAD)
    return h.modules_to_save['default'] if hasattr(h,'modules_to_save') else h
def attach(model):
    with torch.random.fork_rng(devices=[0]):
        layer=nn.Linear(model.model_dim,model.chronos_config.output_patch_size*5,bias=True).to(model.device)
        nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
    model.add_module(HEAD,layer);return model
def load(adapter=None):
    pipe=Chronos2Pipeline.from_pretrained(str(GENERAL),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
    attach(pipe.model)
    if adapter is not None:pipe.model=PeftModel.from_pretrained(pipe.model,str(adapter),is_trainable=False,local_files_only=True)
    return pipe
def canonical(pipe):
    model=extract_model_from_parallel(pipe.model,keep_fp32_wrapper=False)
    if isinstance(model,PeftModel):model=model.merge_and_unload()
    pipe.model=model;model.eval();assert next(model.parameters()).dtype==torch.float32
    return pipe
def native_actions(q):
    support=torch.sort(q.float().clamp_min(0),dim=1).values
    s=support.double();mass=torch.as_tensor(MASS,device=s.device,dtype=torch.float64)[None,:,None]
    center=s[:,10];inverse=mass/s.clamp_min(1);actions=[center,(mass*s).sum(1)]
    for mask in (s>0,s>=3e5,s>=1e6):
        w=inverse*mask;total=w.sum(1);index=(w.cumsum(1)<total[:,None]/2).sum(1).clamp(0,20)
        selected=torch.gather(s,1,index[:,None])[...,0,:]
        actions.append(torch.where(total>1e-12,selected,center))
    return torch.stack(actions,-1).float(),center.float().clamp_min(1)
def decisions(model,q,hidden):
    base,scale=native_actions(q);patch=body(model).chronos_config.output_patch_size
    logits=head(model)(hidden.float()).float().reshape(hidden.shape[0],hidden.shape[1]*patch,5)
    assert logits.shape==base.shape
    raw=base+scale[...,None]*logits
    assert torch.isfinite(raw).all()
    return raw.clamp_min(0),{'raw_point_actions':raw,'baseline_actions':base,'scale':scale,'linear_logits':logits}
def packet(o):
    p=HERE/'inputs'/f'{o}.npz';m=read(p.with_suffix('.json'))
    assert sha(p)==m['input_sha256'] and sha(HERE/'PREDECLARED.json')==m['plan_sha256']
    assert not m['current_forecast_truth_present'] and m['no_new_sunday_access'] and m['max_observation_original']==o-1
    with np.load(p,allow_pickle=False) as f:return f['history'].copy(),f['timestamps'].copy(),f['future_timestamps'].copy(),m
def label_isolation(h,t):
    pipe=load();model=pipe.model;model.eval();cache={}
    hook=model.output_patch_embedding.register_forward_pre_hook(lambda module,args:cache.update(hidden=args[0]))
    full=core.prepared(h,t,30)[0]['context'].cuda();cut=144
    cov=torch.full((32,289),torch.nan,device='cuda');cov[30:]=full[30:,cut:cut+289]
    target=full[:,cut:cut+289].clone();target[30:]=torch.nan
    kwargs={'context':full[:,:cut],'group_ids':torch.zeros(32,device='cuda',dtype=torch.long),
        'future_covariates':cov,'num_output_patches':19}
    try:
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            a=model(**kwargs,future_target=target);pa,_=decisions(model,a.quantile_preds,cache.pop('hidden'))
            b=model(**kwargs,future_target=target*1.7);pb,_=decisions(model,b.quantile_preds,cache.pop('hidden'))
        torch.testing.assert_close(a.quantile_preds,b.quantile_preds,rtol=0,atol=0);torch.testing.assert_close(pa,pb,rtol=0,atol=0)
        assert abs(float(a.loss)-float(b.loss))>1e-9
        write(HERE/'LABEL_ISOLATION.json',{'passed':True,'native_and_point_predictions_bitwise_equal':True,
            'labels_changed_loss_not_predictions':True,'fixture_cut_weekday':cut,'fixture_max_original_label':722,
            'fixture_is_allowed_past_only':True,'externalFIT_labels_scored':False})
    finally:hook.remove()
    del model,pipe;free()
class Capture(core.Capture):
    def on_train_begin(self,args,state,control,model=None,**kwargs):
        params=[(n,p.numel()) for n,p in model.named_parameters() if p.requires_grad]
        assert params and all('lora_' in n or (HEAD in n and 'original_module' not in n) for n,_ in params)
        total=sum(p.numel() for p in model.parameters());assert sum(v for _,v in params)/total<.02
        hs=head(model);assert torch.count_nonzero(hs.weight)==0 and torch.count_nonzero(hs.bias)==0
        write(self.folder/'trainable_parameters.json',{'trainable':sum(v for _,v in params),'total':total,'names':[n for n,_ in params],
            'LoRA_trainable':sum(v for n,v in params if 'lora_' in n),'decision_head_trainable':sum(v for n,v in params if HEAD in n),
            'base_weights_frozen':True,'head_zero_initialized':True})
    def on_step_end(self,args,state,control,model=None,**kwargs):
        super().on_step_end(args,state,control,model=model,**kwargs)
        if state.global_step==self.steps:
            h=head(model);assert torch.count_nonzero(h.weight)>0
            np.savez_compressed(self.folder/'head_weights.npz',weight=h.weight.detach().float().cpu().numpy(),bias=h.bias.detach().float().cpu().numpy())
def fit(h,t,meta,folder,steps):
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True);torch.manual_seed(1903);torch.cuda.manual_seed_all(1903);np.random.seed(1903);random.seed(1903)
    # Nativefit constructs a fresh model before PEFT; reproduce that construction explicitly, then attach the branch.
    pipe=Chronos2Pipeline.from_pretrained(str(GENERAL),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
    model=Chronos2Model(copy.deepcopy(pipe.model.config)).to(pipe.model.device);model.load_state_dict(pipe.model.state_dict())
    del pipe;attach(model);model=get_peft_model(model,LoraConfig(**{**core.LORA,'modules_to_save':[HEAD]}))
    items=core.prepared(h,t,30);item=items[0]
    np.savez_compressed(folder/'prepared.npz',context=item['context'].numpy(),future_covariates=item['future_covariates'].numpy())
    cache={};hook=body(model).output_patch_embedding.register_forward_pre_hook(lambda module,args:cache.update(hidden=args[0]))
    draws=[];records=[]
    class TracedDataset(Chronos2Dataset):
        def _construct_slice(self,input_idx):
            if self.mode!=DatasetMode.TRAIN:return super()._construct_slice(input_idx)
            shadow=np.random.RandomState();shadow.set_state(np.random.get_state());full=self.inputs[input_idx]['context']
            cut=int(shadow.randint(self.min_past,full.shape[-1]-self.prediction_length+1))
            result=super()._construct_slice(input_idx);context,target,cov,nt=result
            assert nt==30 and cut>=144 and cut+289<=len(h)
            torch.testing.assert_close(context,full[:,max(0,cut-self.context_length):cut],rtol=0,atol=0,equal_nan=True)
            torch.testing.assert_close(target[:30],full[:30,cut:cut+289],rtol=0,atol=0,equal_nan=True)
            assert torch.isnan(target[30:]).all() and torch.isnan(cov[:30]).all()
            draws.append({'cut_weekday':cut,'maximum_target_original':cut+288+290,'context_last_original':cut-1+290})
            return result
    class DecisionTrainer(Chronos2Trainer):
        def compute_loss(self,model,inputs,return_outputs=False,**kwargs):
            native,out=super().compute_loss(model,inputs,return_outputs=True,**kwargs)
            latent=cache.pop('hidden');assert latent.requires_grad
            actions,_=decisions(model,out.quantile_preds.float(),latent)
            target=inputs['future_target'].float()[:30];actions=actions[:30,:target.shape[-1]]
            terms=torch.stack([core.risk_terms(actions[...,k],target,meta['target_normalizers'])[k] for k in range(5)])
            aux=terms.mean();loss=native+aux;assert torch.isfinite(loss) and loss.requires_grad
            if steps==2 and self.state.global_step==0:
                parameters=[p for p in head(model).parameters() if p.requires_grad]
                grads=torch.autograd.grad(aux,parameters,retain_graph=True)
                norms=[float(g.detach().norm()) for g in grads];assert all(np.isfinite(norms)) and sum(norms)>0
                write(folder/'HEAD_GRADIENT.json',{'finite_nonzero':True,'head_gradient_norms':norms,'forecast_hidden_requires_grad':True})
            if self.state.global_step%25==0:
                row={'step':int(self.state.global_step),'native_loss':float(native.detach()),'own_action_risk_terms':terms.detach().cpu().tolist()}
                records.append(row);print('FIVE_ACTION_TRAIN',row,flush=True)
            out.loss=loss;return (loss,out) if return_outputs else loss
    data=TracedDataset(items,context_length=576,prediction_length=289,batch_size=32,output_patch_size=16,min_past=144,mode=DatasetMode.TRAIN)
    args=TrainingArguments(output_dir=str(folder/'trainer'),per_device_train_batch_size=32,per_device_eval_batch_size=32,
        learning_rate=1e-5,lr_scheduler_type='linear',warmup_ratio=0.,optim='adamw_torch_fused',logging_strategy='steps',
        logging_steps=25 if steps>2 else 1,disable_tqdm=True,report_to='none',max_steps=steps,gradient_accumulation_steps=1,
        dataloader_num_workers=0,tf32=False,bf16=True,save_only_model=True,prediction_loss_only=True,save_total_limit=1,
        save_strategy='no',eval_strategy='no',seed=1903,data_seed=1903)
    args._n_gpu=1;trainer=DecisionTrainer(model=model,args=args,train_dataset=data,callbacks=[Capture(folder,steps)])
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    try:
        with sdpa_kernel(SDPBackend.MATH):trainer.train()
    finally:hook.remove();cache.clear()
    adapter=folder/f'step_{steps}';assert (adapter/'adapter_model.safetensors').exists() and records and draws
    write(folder/'fit.json',{'steps':steps,'seed':1903,'draws':draws,'risk_log':records,'own_risk_per_action':True,
        'base_weights_frozen':True,'head_and_LoRA_end_to_end':True,'seconds':time.perf_counter()-start,
        'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'adapter_sha256':sha(adapter/'adapter_model.safetensors')})
    result=Chronos2Pipeline(model=trainer.model);del trainer;free();return result,adapter
def forecast(pipe,h,t,f):
    canonical(pipe);model=pipe.model;items=core.prepared(h,t,30,f);item=items[0]
    cache={};captured={};calls=[]
    before=model.output_patch_embedding.register_forward_pre_hook(lambda module,args:cache.update(hidden=args[0]))
    def after(module,args,kwargs,out):
        ids=kwargs['group_ids'];_,counts=torch.unique(ids,return_counts=True);assert counts.tolist()==[32]
        assert torch.isnan(kwargs['future_covariates'][:30]).all()
        latent=cache.pop('hidden');points,trace=decisions(model,out.quantile_preds.float(),latent)
        captured.update({k:v.detach().float().cpu().numpy() for k,v in trace.items()})
        captured.update(native_quantiles=out.quantile_preds.detach().float().cpu().numpy(),query_hidden=latent.detach().float().cpu().numpy(),
            point_actions=points.detach().float().cpu().numpy(),head_weight=head(model).weight.detach().float().cpu().numpy(),
            head_bias=head(model).bias.detach().float().cpu().numpy())
        calls.append({'group_counts':counts.cpu().tolist(),'future_target_rows_all_NaN':True})
    after_hook=model.register_forward_hook(after,with_kwargs=True)
    try:
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):pipe.predict(items,prediction_length=289,context_length=2048,batch_size=32,cross_learning=False)
    finally:before.remove();after_hook.remove()
    assert len(calls)==1 and captured['point_actions'].shape==(32,304,5) and captured['native_quantiles'].shape==(32,21,304)
    captured['future_timestamps']=f;return captured,calls
def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert sha(GENERAL/'model.safetensors')=='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
    assert sha(HERE/'lora_core34.py')==read(HERE/'CORE_REUSE.json')['source_sha256']
    sources={}
    for name,digest in read(HERE/'source_reference.json').items():
        p=Path(importlib.import_module(name).__file__);assert sha(p)==digest;sources[name]={'path':str(p),'sha256':digest}
    (HERE/'trained').mkdir(exist_ok=True)
    write(HERE/'trained/environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'sources':sources,'worker_sha256':sha(__file__),'model_format':'nativeChronos2 plusLinear5actionPEFTmodules_to_save',
        'linear_layout':'patch_position_then_risk','decoder_weight_accumulation':'float64 thenF32points','new_packages_installed':False})
    h,t,f,m=packet(861);label_isolation(h,t)
    pipe,adapter=fit(h,t,m,HERE/'smoke',2);a,_=forecast(pipe,h,t,f);del pipe;free()
    pipe=load(adapter);b,_=forecast(pipe,h,t,f);del pipe;free()
    for key in ('native_quantiles','point_actions','head_weight','head_bias'):np.testing.assert_allclose(a[key],b[key],rtol=1e-5,atol=1)
    pipe=load(adapter);c,_=forecast(pipe,h,t,f);del pipe;free()
    for key in ('native_quantiles','point_actions','head_weight','head_bias'):np.testing.assert_array_equal(b[key],c[key])
    np.savez_compressed(HERE/'smoke/replay_fields.npz',**{f'{arm}_{key}':fields[key] for arm,fields in (('memory',a),('reload1',b),('reload2',c)) for key in ('native_quantiles','point_actions','head_weight','head_bias')})
    write(HERE/'smoke/SMOKE.json',{'status':'passed','point_memory_vs_reload_max_abs':float(np.max(abs(a['point_actions']-b['point_actions']))),
        'native_memory_vs_reload_max_abs':float(np.max(abs(a['native_quantiles']-b['native_quantiles']))),
        'two_reloads_bitwise':True,'externalFIT_labels_scored':False,'final_fresh_restart':True})
    for o in (861,1150):
        h,t,f,m=packet(o);folder=HERE/'models'/str(o);pipe,adapter=fit(h,t,m,folder,300);del pipe;free()
        old=Path('/root/aie1903/roadmap_cell30_batch34_20261112/repair01/models')/str(o)/'target30'
        with np.load(old/'prepared.npz',allow_pickle=False) as a,np.load(folder/'prepared.npz',allow_pickle=False) as b:
            equal=all(np.array_equal(a[k],b[k],equal_nan=True) for k in a.files)
        same=read(old/'fit.json')['draws']==read(folder/'fit.json')['draws']
        pipe=load(adapter);fields,calls=forecast(pipe,h,t,f);del pipe;free()
        out=HERE/'trained'/f'{o}.npz';np.savez_compressed(out,**fields)
        write(out.with_suffix('.json'),{'origin':o,'steps':300,'seed':1903,'input_sha256':m['input_sha256'],'output_sha256':sha(out),
            'adapter_path':str(adapter.relative_to(HERE)),'adapter_sha256':sha(adapter/'adapter_model.safetensors'),
            'matched34_prepared_bitwise':equal,'matched34_cut_draws_equal':same,'actual_group_calls':calls,
            'new_sunday_access':False,'current_forecast_truth_used':False,'learned_five_actions_actually_saved':True,
            'raw_negative_point_actions':int((fields['raw_point_actions']<0).sum())})
        print('FIVE_ACTION_FINAL_COMPLETE',o,'prepared_match34',equal,'draws_match34',same,flush=True)
    write(HERE/'TERMINAL.json',{'status':'complete','new300step_LoRA_and_decision_head_fits':2,'unscored2step_smoke':1,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
