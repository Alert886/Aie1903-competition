"""True 30-target joint adaptation and matched peak-window oversampling."""
import os
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HOME']='/ai/aie1903/.cache/huggingface'
from pathlib import Path
import argparse,sys,json,hashlib,time,traceback,subprocess,gc,random
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from chronos.chronos2.preprocess import from_list_of_dicts
from chronos.chronos2.dataset import Chronos2Dataset,DatasetMode
import chronos.chronos2.pipeline as pipeline_module
sys.path.insert(0,'/ai/aie1903/incoming')
import chronos_lora_validation as core

BASE=Path('/ai/aie1903')
OUT=BASE/'work/cell30_joint_peak_training_20261106_v1'
OLD=BASE/'work/r83_reconstruction_v1/competition'
ORIGINS=[625,861,1150,1439,1728]
ALL=[336,*ORIGINS]
PRIMARY=[861,1150,1439]
SEEDS=[42,1903]
METHODS=['joint','joint_peak']
STEPS=[100,300]
H=289
LEVELS=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(path)
def data():
    frame=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv')
    dates=pd.date_range(pd.to_datetime(frame.iloc[0,0]),periods=len(frame)+H,freq='5min')
    return frame,frame.iloc[:,1:].to_numpy(float),dates

def peak_cutoffs(observed):
    n=len(observed);rows=[]
    for s in range(144,n-H+1,12):
        energy=np.square(observed[s:s+H]/1e6).ravel()
        cutoff=np.quantile(energy,.95)
        rows.append(dict(cutoff=s,energy=float(energy[energy>=cutoff].mean())))
    chosen=[]
    for row in sorted(rows,key=lambda r:(-r['energy'],r['cutoff'])):
        if all(abs(row['cutoff']-r['cutoff'])>=72 for r in chosen):chosen.append(row)
        if len(chosen)==4:break
    return sorted(chosen,key=lambda r:r['cutoff'])

def inputs(values,dates,o,method):
    observed=np.array(values[:o],dtype='float32',order='C',copy=True)
    cov=core.clock(dates[:o])
    def task(end):
        return dict(target=observed[:end].T.copy(),past_covariates=dict(sin_tod=cov[0,:end],cos_tod=cov[1,:end]))
    selected=peak_cutoffs(observed) if method=='joint_peak' else []
    repeats=3*len(selected) if selected else 1
    tasks=[task(o) for _ in range(repeats)]+[task(r['cutoff']+H) for r in selected]
    prepared=from_list_of_dicts(tasks,prediction_length=H,known_covariates_names=['sin_tod','cos_tod'])
    for p in prepared:
        assert p['n_targets']==30 and p['n_covariates']==2 and p['n_future_covariates']==2
        assert p['context'].shape[0]==32 and p['context'].shape[1]<=o
    return prepared,set(range(repeats,len(tasks))),selected

def predict(model,values,dates,o):
    observed=np.array(values[:o],dtype='float32',order='C',copy=True)
    cov=core.clock(dates[:o+H])
    tasks=[dict(target=observed.T.copy(),past_covariates=dict(sin_tod=cov[0,:o],cos_tod=cov[1,:o]),
                future_covariates=dict(sin_tod=cov[0,o:o+H],cos_tod=cov[1,o:o+H]))]
    prepared=from_list_of_dicts(tasks,prediction_length=H)
    with torch.inference_mode():
        output=model.predict(prepared,prediction_length=H,context_length=2048,batch_size=32,cross_learning=False)
    assert len(output)==1 and output[0].shape==(30,21,H),str([a.shape for a in output])
    q=output[0].detach().cpu().numpy().transpose(1,2,0).astype(float)
    q=np.sort(np.maximum(q,0),axis=0)
    assert q.shape==(21,H,30) and np.isfinite(q).all()
    return q

def register():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():return
    write(OUT/'plan.json',dict(source_sha256=sha(__file__),methods=METHODS,origins=ORIGINS,primary=PRIMARY,seeds=SEEDS,checkpoints=STEPS,
      initialization='Pinned frozen Chronos-2, fresh LoRA for every origin/method/seed',
      training='One 30-target task with two clock covariates, 32 variates/group; all target rows share same group id; batch32, context576,min_past144,lr1e-5,300steps,bf16,tf32False',
      peak_method='25% of task sampling probability assigned to up to4 high observed-energy completed289-row windows separated>=72 rows; 75% uniform full-prefix slicing. No observations at/after origin.',
      peak_selection='Top5% squared raw observed traffic energy within each completed window, computed from the current observed prefix only',
      inference='Same 30-target+2-clock group (32 total series), no duplicated per-cell clock covariates; all21 native quantiles01..99 retained',
      controls='Published old independent-adapter joint dataframe inference and new native32 inference from same old adapters; isolate inference structure and retraining',
      parameter_budget='Same300 optimizer steps/batch32 for joint versus joint_peak; old independent training batch24 differs in target count, not an equal-compute causal ablation',
      reference='Published guarded joint_cells_temporal_minimax development candidate',
      gate='All five pooled metrics improve against published candidate; MAE/RMSE together improve in >=2/3 primary windows',
      history_previously_explored=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False))

def train(model,prepared,peak_indices,folder,seed,steps,captures):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
    original=pipeline_module.Chronos2Dataset
    draws={'uniform':0,'peak':0}
    class PeakDataset(Chronos2Dataset):
        def _construct_slice(self,input_idx):
            if self.mode==DatasetMode.TRAIN:
                if input_idx in peak_indices:
                    draws['peak']+=1;mode=self.mode;self.mode=DatasetMode.VALIDATION
                    try:return super()._construct_slice(input_idx)
                    finally:self.mode=mode
                draws['uniform']+=1
            return super()._construct_slice(input_idx)
    callback=core.CaptureAdapter(folder,captures)
    pipeline_module.Chronos2Dataset=PeakDataset
    try:
        result=model.fit(prepared,prediction_length=H,finetune_mode='lora',lora_config=core.LORA_CONFIG,
          context_length=576,min_past=144,learning_rate=1e-5,num_steps=steps,batch_size=32,
          output_dir=folder/'trainer',callbacks=[callback],tf32=False,bf16=True,seed=seed,data_seed=seed,
          logging_steps=25 if steps>2 else 1,disable_tqdm=True,report_to='none',dataloader_num_workers=0)
    finally:pipeline_module.Chronos2Dataset=original
    write(folder/'training_log.json',callback.losses);write(folder/'sampler_draws.json',draws)
    return result,draws

def smoke():
    register();frame,y,dates=data();o=625
    prepared,peaks,selected=inputs(y,dates,o,'joint_peak')
    changed=np.vstack([y,np.full((H,30),1e12)]);changed[o:]=1e12
    other,other_peaks,other_selected=inputs(changed,dates,o,'joint_peak')
    assert selected==other_selected and peaks==other_peaks
    for a,b in zip(prepared,other):
        for key in ['context','future_covariates']:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0,equal_nan=True)
    dataset=Chronos2Dataset(prepared[:1],context_length=576,prediction_length=H,batch_size=32,output_patch_size=16,min_past=144,mode=DatasetMode.TRAIN)
    batch=next(iter(dataset));assert len(torch.unique(batch['group_ids']))==1 and batch['future_target'].shape==(32,H)
    assert torch.isfinite(batch['future_target'][:30]).all() and torch.isnan(batch['future_target'][30:]).all()
    folder=OUT/'smoke';folder.mkdir(exist_ok=True)
    model=core.load_base();torch.cuda.reset_peak_memory_stats()
    fitted,draws=train(model,prepared,peaks,folder,42,2,[2]);del fitted,model;core.free()
    restored=Chronos2Pipeline.from_pretrained(folder/'step_2',local_files_only=True,device_map='cuda')
    q=predict(restored,y,dates,o);np.testing.assert_array_equal(q,predict(restored,changed,dates,o))
    native_levels=np.array(restored.model.chronos_config.quantiles);np.testing.assert_array_equal(LEVELS,native_levels)
    write(OUT/'smoke.json',dict(status='passed',group_size=32,target_count=30,one_shared_group=True,checkpoint_reload=True,
      levels=LEVELS.tolist(),prediction_shape=list(q.shape),future_mutation_equal=True,peak_windows=selected,
      peak_memory_bytes=torch.cuda.max_memory_allocated(),sampler_draws=draws))
    print(json.dumps(read(OUT/'smoke.json')),flush=True)

def worker(method,o,seed):
    frame,y,dates=data();prepared,peak_indices,selected=inputs(y,dates,o,method)
    changed=np.vstack([y,np.full((H,30),1e12)]);changed[o:]=1e12
    other,other_indices,other_selected=inputs(changed,dates,o,method)
    assert selected==other_selected and peak_indices==other_indices
    for a,b in zip(prepared,other):
        for key in ['context','future_covariates']:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0,equal_nan=True)
    path=OUT/f'models/{method}/{o}/s{seed}';attempt=1
    while (path/f'attempt_{attempt}').exists():attempt+=1
    folder=path/f'attempt_{attempt}';folder.mkdir(parents=True)
    prefix=OLD/f'round48_cell30_causal_state_20261104/prefix_{o}.csv'
    assert pd.read_csv(prefix).shape==(o,31)
    write(folder/'input_provenance.json',dict(origin=o,max_training_label=o-1,input_sha256=sha(prefix),method=method,
       peak_windows=selected,peak_input_indices=sorted(peak_indices),total_tasks=len(prepared),future_mutation_equal=True))
    model=core.load_base();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    fitted,draws=train(model,prepared,peak_indices,folder,seed,300,STEPS);del fitted,model;core.free()
    for step in STEPS:
        adapter=folder/f'step_{step}'
        restored=Chronos2Pipeline.from_pretrained(adapter,local_files_only=True,device_map='cuda')
        q=predict(restored,y,dates,o);np.testing.assert_array_equal(q,predict(restored,changed,dates,o))
        target=OUT/f'quantiles/{o}/{method}/step{step}/s{seed}';target.mkdir(parents=True,exist_ok=True);np.save(target/'quantiles.npy',q)
        write(target/'complete.json',dict(origin=o,method=method,seed=seed,steps=step,levels=LEVELS.tolist(),
          max_training_label=o-1,input_sha256=sha(prefix),adapter=str(adapter.relative_to(OUT)),
          adapter_sha256=sha(adapter/'adapter_model.safetensors'),prediction_sha256=sha(target/'quantiles.npy'),future_mutation_equal=True))
        del restored;core.free()
    write(path/'complete.json',dict(origin=o,method=method,seed=seed,steps=STEPS,adapter_attempt=attempt,sampler_draws=draws,
       peak_memory_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start))
    print('JOINT_JOB_COMPLETE',method,o,seed,time.monotonic()-start,flush=True)

def references():
    frame,y,dates=data();model=core.load_base()
    for o in ALL:
        target=OUT/f'controls/{o}/frozen_native32'
        if (target/'complete.json').exists():continue
        q=predict(model,y,dates,o);changed=np.vstack([y,np.full((H,30),1e12)]);changed[o:]=1e12
        np.testing.assert_array_equal(q,predict(model,changed,dates,o))
        target.mkdir(parents=True,exist_ok=True);np.save(target/'quantiles.npy',q)
        write(target/'complete.json',dict(origin=o,max_observation=o-1,future_mutation_equal=True,prediction_sha256=sha(target/'quantiles.npy'),levels=LEVELS.tolist()))
    del model;core.free()
    for o in ORIGINS:
        for seed in SEEDS:
            target=OUT/f'controls/{o}/old_adapter_native32/s{seed}'
            if (target/'complete.json').exists():continue
            source=read(BASE/f'work/cell30_chronos_lora_v1/predictions/{o}/step300/s{seed}/complete.json')
            path=BASE/'work/cell30_chronos_lora_v1'/source['adapter'];assert source['max_training_label']<o and sha(path/'adapter_model.safetensors')==source['adapter_sha256']
            model=Chronos2Pipeline.from_pretrained(path,local_files_only=True,device_map='cuda')
            q=predict(model,y,dates,o);changed=np.vstack([y,np.full((H,30),1e12)]);changed[o:]=1e12
            np.testing.assert_array_equal(q,predict(model,changed,dates,o))
            target.mkdir(parents=True,exist_ok=True);np.save(target/'quantiles.npy',q)
            write(target/'complete.json',dict(origin=o,seed=seed,max_training_label=o-1,source_adapter_sha256=source['adapter_sha256'],
              future_mutation_equal=True,levels=LEVELS.tolist(),prediction_sha256=sha(target/'quantiles.npy')))
            del model;core.free()
    write(OUT/'reference_complete.json',dict(status='complete',origins=ALL))

def run(jobs):
    register();assert read(OUT/'smoke.json')['status']=='passed'
    write(OUT/'driver_runtime.json',dict(source_sha256=sha(__file__),registered_source_sha256=read(OUT/'plan.json')['source_sha256'],
       workers=jobs,infrastructure_amendment='Read immutable original prefix CSV instead of concurrent duplicate writes',model_config_changed=False))
    pending=[(m,o,s) for o in ORIGINS for m in METHODS for s in SEEDS if not (OUT/f'models/{m}/{o}/s{s}/complete.json').exists()]
    active={};errors=[];logs=OUT/'job_logs';logs.mkdir(exist_ok=True);(OUT/'prefixes').mkdir(exist_ok=True)
    total=len(ORIGINS)*len(METHODS)*len(SEEDS)
    def state(status):
        complete=[f'{m}/{o}/s{s}' for o in ORIGINS for m in METHODS for s in SEEDS if (OUT/f'models/{m}/{o}/s{s}/complete.json').exists()]
        write(OUT/'execution_state.json',dict(status=status,total_jobs=total,completed=complete,active=list(active),pending=len(pending),failures=errors,automatic_submission=False))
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
    state('building_controls');references();state('predictions_complete')
    print('JOINT_TRAINING_AND_CONTROLS_COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--run',action='store_true');parser.add_argument('--jobs',type=int,default=2);parser.add_argument('--worker',nargs=3)
    args=parser.parse_args()
    try:
        if args.smoke:smoke()
        elif args.worker:worker(args.worker[0],int(args.worker[1]),int(args.worker[2]))
        elif args.run:run(args.jobs)
        else:register()
    except Exception:
        print(traceback.format_exc(),flush=True);raise
