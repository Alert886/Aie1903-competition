"""Predeclared input/objective/context experiments for a larger Cell30 gain."""
import os
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HOME']='/ai/aie1903/.cache/huggingface'
from pathlib import Path
import sys,json,random,time,gc,traceback,subprocess,argparse
import numpy as np
import pandas as pd
import torch
import chronos.chronos2.trainer as trainer_module
from chronos import Chronos2Pipeline
sys.path.insert(0,'/ai/aie1903/incoming')
import joint_peak_training_20261106 as joint
import chronos_lora_validation as core
sys.path.insert(0,str(joint.OLD/'portal_routes_20261031'))
from round33_protocol import metrics,METRICS

BASE=Path('/ai/aie1903');OUT=BASE/'work/cell30_substantial_training_20261106_v1'
REFERENCE=joint.OUT/'refinement_v1'
REFERENCE_NAME='joint300_meta_flow_clock_mean'
METHODS=['raw_risk','log_joint','raw_long']
ORIGINS=joint.ORIGINS;ALL=joint.ALL;PRIMARY=joint.PRIMARY;H=joint.H;STEPS=[100,300];SEEDS=joint.SEEDS

def risk_terms(prediction,target,normalizers):
    mask=torch.isfinite(target);p=prediction[mask].clamp_min(1);y=target[mask]
    e=p-y;absolute=torch.sqrt(e*e+1);rmse=torch.sqrt(torch.mean(e*e)+1)
    parts=[absolute.mean(),rmse]
    for threshold in [0,3e5,1e6]:
        valid=y>0 if threshold==0 else y>=threshold
        parts.append((absolute[valid]/y[valid]).mean() if bool(valid.any()) else p.sum()*0)
    return torch.stack(parts)/torch.tensor(normalizers,dtype=p.dtype,device=p.device)

def normalizers(values,o):
    prior=[]
    for s in ALL:
        if s+H<=o and (not prior or s>=prior[-1]+H):prior.append(s)
    if prior:
        y=np.concatenate([values[s:s+H] for s in prior]);p=np.concatenate([np.load(REFERENCE/f'predictions/{s}/{REFERENCE_NAME}.npy') for s in prior])
    else:y=values[288:o];p=values[:o-288]
    assert len(y)>0 and all(s+H<=o for s in prior)
    norms=metrics(y,p)/np.array([1,1,100,100,100]);norms=np.maximum(norms,[1,1,1e-6,1e-6,1e-6])
    return norms.tolist(),prior

def transform(values,o,method):
    observed=np.array(values[:o],dtype=float,order='C',copy=True)
    return np.log1p(np.maximum(observed,0)) if method=='log_joint' else observed

def predict(model,values,dates,o,method):
    q=joint.predict(model,transform(values,o,method),dates,o)
    if method=='log_joint':
        with np.errstate(over='raise',invalid='raise'):q=np.expm1(q)
    assert np.isfinite(q).all() and (q>=0).all()
    return q

def register():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():return
    joint.write(OUT/'plan.json',dict(source_sha256=joint.sha(__file__),methods=METHODS,origins=ORIGINS,primary=PRIMARY,seeds=SEEDS,checkpoints=STEPS,
      reference='Latest published joint300_meta_flow_clock_mean, not older R83/LoRA',
      practical_target='All five pooled errors lower by >=0.1% versus latest candidate, MAE/RMSE together lower in>=2/3 primary windows; amplitude goal, not a statistical-significance claim',
      raw_risk='30-target raw joint LoRA, context576; ordinary quantile loss plus1.0 times equal five normalized ORIGINAL-UNIT median forecast risks',
      normalizers='Latest reference errors on earliest-first disjoint fully completed past forecasts; prefix seasonal naive fallback; no current/future validation labels',
      log_joint='log1p target transform, joint LoRA, context576; inverse expm1 for all21 quantiles',
      raw_long='Raw joint LoRA, train context1152 instead of576, same inference context2048; early short prefixes naturally truncate',
      common='Frozen pinned Chronos-2 initialization, rank8/alpha16,lr1e-5,300steps,batch32,min_past144,bf16,tf32False; two independent seeds',
      future_mutation='Compare prepared training tensors, normalizers, and reloaded forecast outputs when all values at/after origin are mutated',
      budgets='30 independent fits,60 checkpoints; no foundation download or raw data change',
      history_previously_explored=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False))

def risk_gradient_check():
    rng=np.random.default_rng(1903);truth=np.exp(rng.normal(np.log(8e5),1,(5,20)))
    p=truth*rng.uniform(.7,1.3,truth.shape);truth[-1,:]=np.nan
    normal=[4e5,8e5,.3,.3,.25]
    pt=torch.tensor(p,dtype=torch.float64,requires_grad=True);yt=torch.tensor(truth,dtype=torch.float64)
    loss=risk_terms(pt,yt,normal).mean();g=torch.autograd.grad(loss,pt)[0].detach().numpy()
    errors=[]
    for idx in [(0,0),(1,3),(2,9),(4,5)]:
        delta=np.zeros_like(p);delta[idx]=1
        numeric=(risk_terms(torch.tensor(p+delta),yt,normal).mean()-risk_terms(torch.tensor(p-delta),yt,normal).mean()).item()/2
        errors.append(abs(numeric-g[idx]))
    assert max(errors)<1e-9 and (g[-1]==0).all()
    return dict(max_gradient_error=max(errors),masked_covariate_gradients_zero=True)

def fit(base,inputs,folder,method,seed,steps,capture,norms):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
    callback=core.CaptureAdapter(folder,capture);original=trainer_module.Chronos2Trainer;records=[]
    if method=='raw_risk':
        class RiskTrainer(original):
            def compute_loss(self,model,inputs,return_outputs=False,**kwargs):
                quantile_loss,outputs=super().compute_loss(model,inputs,return_outputs=True,**kwargs)
                target=inputs['future_target'].float();p=outputs.quantile_preds[:,10,:target.shape[-1]].float()
                terms=risk_terms(p,target,norms);aux=terms.mean();loss=quantile_loss+aux
                assert torch.isfinite(loss) and loss.requires_grad
                if self.state.global_step%25==0:
                    records.append(dict(step=int(self.state.global_step),quantile_loss=float(quantile_loss.detach()),risk_terms=terms.detach().cpu().tolist(),aux_loss=float(aux.detach())))
                outputs.loss=loss
                return (loss,outputs) if return_outputs else loss
        trainer_module.Chronos2Trainer=RiskTrainer
    try:
        result=base.fit(inputs,prediction_length=H,finetune_mode='lora',lora_config=core.LORA_CONFIG,
          context_length=1152 if method=='raw_long' else 576,min_past=144,learning_rate=1e-5,num_steps=steps,batch_size=32,
          output_dir=folder/'trainer',callbacks=[callback],tf32=False,bf16=True,seed=seed,data_seed=seed,
          logging_steps=25 if steps>2 else 1,disable_tqdm=True,report_to='none',dataloader_num_workers=0)
    finally:trainer_module.Chronos2Trainer=original
    joint.write(folder/'training_log.json',callback.losses);joint.write(folder/'risk_loss_log.json',records)
    return result

def prepared_pair(values,dates,o,method):
    observed=transform(values,o,method);prepared,_,_=joint.inputs(observed,dates,o,'joint')
    changed=np.vstack([values,np.full((H,30),1e12)]);changed[o:]=1e12
    other,_,_=joint.inputs(transform(changed,o,method),dates,o,'joint')
    for a,b in zip(prepared,other):
        for key in ['context','future_covariates']:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0,equal_nan=True)
    norm,prior=normalizers(values,o);mutated_norm,mutated_prior=normalizers(changed,o)
    np.testing.assert_array_equal(norm,mutated_norm);assert prior==mutated_prior
    return prepared,changed,norm,prior

def smoke():
    register();checks=risk_gradient_check();frame,values,dates=joint.data();records=[]
    for method,o in [('raw_risk',625),('log_joint',625),('raw_long',1728)]:
        folder=OUT/'smoke'/method;folder.mkdir(parents=True,exist_ok=True)
        prepared,changed,norm,prior=prepared_pair(values,dates,o,method)
        base=core.load_base();torch.cuda.reset_peak_memory_stats();fitted=fit(base,prepared,folder,method,42,2,[2],norm)
        del fitted,base;core.free()
        model=Chronos2Pipeline.from_pretrained(folder/'step_2',local_files_only=True,device_map='cuda')
        q=predict(model,values,dates,o,method);np.testing.assert_array_equal(q,predict(model,changed,dates,o,method))
        records.append(dict(method=method,origin=o,shape=list(q.shape),future_mutation_equal=True,peak_memory_bytes=torch.cuda.max_memory_allocated()))
        del model;core.free()
    joint.write(OUT/'smoke.json',dict(status='passed',gradient_check=checks,methods=records));print(json.dumps(joint.read(OUT/'smoke.json')),flush=True)

def worker(method,o,seed):
    frame,values,dates=joint.data();prepared,changed,norm,prior=prepared_pair(values,dates,o,method)
    parent=OUT/f'models/{method}/{o}/s{seed}';attempt=1
    while (parent/f'attempt_{attempt}').exists():attempt+=1
    folder=parent/f'attempt_{attempt}';folder.mkdir(parents=True)
    joint.write(folder/'input_provenance.json',dict(origin=o,max_training_label=o-1,method=method,normalizers=norm,normalizer_prior=prior,
        input_sha256=joint.sha(joint.OLD/f'round48_cell30_causal_state_20261104/prefix_{o}.csv'),future_mutation_equal=True))
    base=core.load_base();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    fitted=fit(base,prepared,folder,method,seed,300,STEPS,norm);del fitted,base;core.free()
    for step in STEPS:
        adapter=folder/f'step_{step}';model=Chronos2Pipeline.from_pretrained(adapter,local_files_only=True,device_map='cuda')
        q=predict(model,values,dates,o,method);np.testing.assert_array_equal(q,predict(model,changed,dates,o,method))
        target=OUT/f'quantiles/{o}/{method}/step{step}/s{seed}';target.mkdir(parents=True,exist_ok=True);np.save(target/'quantiles.npy',q)
        joint.write(target/'complete.json',dict(origin=o,method=method,seed=seed,steps=step,levels=joint.LEVELS.tolist(),max_training_label=o-1,
            future_mutation_equal=True,adapter=str(adapter.relative_to(OUT)),adapter_sha256=joint.sha(adapter/'adapter_model.safetensors'),prediction_sha256=joint.sha(target/'quantiles.npy')))
        del model;core.free()
    joint.write(parent/'complete.json',dict(origin=o,method=method,seed=seed,steps=STEPS,adapter_attempt=attempt,seconds=time.monotonic()-start,peak_memory_bytes=torch.cuda.max_memory_allocated()))
    print('SUBSTANTIAL_JOB_COMPLETE',method,o,seed,time.monotonic()-start,flush=True)

def run(jobs):
    register();assert joint.read(OUT/'smoke.json')['status']=='passed'
    pending=[(m,o,s) for o in ORIGINS for m in METHODS for s in SEEDS if not (OUT/f'models/{m}/{o}/s{s}/complete.json').exists()]
    active={};errors=[];logs=OUT/'job_logs';logs.mkdir(exist_ok=True)
    def state(status):
        complete=[f'{m}/{o}/s{s}' for o in ORIGINS for m in METHODS for s in SEEDS if (OUT/f'models/{m}/{o}/s{s}/complete.json').exists()]
        joint.write(OUT/'execution_state.json',dict(status=status,total_jobs=30,completed=complete,active=list(active),pending=len(pending),failures=errors,automatic_submission=False))
    while pending or active:
        while pending and len(active)<jobs and not errors:
            m,o,s=pending.pop(0);key=f'{m}_{o}_s{s}';stream=(logs/(key+'.log')).open('w')
            process=subprocess.Popen([sys.executable,'-u',__file__,'--worker',m,str(o),str(s)],stdout=stream,stderr=subprocess.STDOUT)
            active[key]=(process,stream);print('START',key,flush=True)
        state('running')
        for key,(process,stream) in list(active.items()):
            code=process.poll()
            if code is None:continue
            stream.close();del active[key]
            if code:errors.append(dict(job=key,exit_code=code))
            print('END',key,code,flush=True)
        if errors and not active:state('failed');raise RuntimeError(str(errors))
        if pending or active:time.sleep(5)
    # The log transform needs its own native frozen reference/cold forecast.
    frame,y,dates=joint.data();base=core.load_base()
    for o in ALL:
        target=OUT/f'controls/{o}/frozen_log_joint'
        if (target/'complete.json').exists():continue
        q=predict(base,y,dates,o,'log_joint');changed=np.vstack([y,np.full((H,30),1e12)]);changed[o:]=1e12
        np.testing.assert_array_equal(q,predict(base,changed,dates,o,'log_joint'))
        target.mkdir(parents=True,exist_ok=True);np.save(target/'quantiles.npy',q)
        joint.write(target/'complete.json',dict(origin=o,max_observation=o-1,levels=joint.LEVELS.tolist(),future_mutation_equal=True,prediction_sha256=joint.sha(target/'quantiles.npy')))
    state('predictions_complete');print('ALL30_FITS_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--jobs',type=int,default=4);p.add_argument('--worker',nargs=3);a=p.parse_args()
    try:
        if a.smoke:smoke()
        elif a.worker:worker(a.worker[0],int(a.worker[1]),int(a.worker[2]))
        elif a.run:run(a.jobs)
        else:register()
    except Exception:print(traceback.format_exc(),flush=True);raise
