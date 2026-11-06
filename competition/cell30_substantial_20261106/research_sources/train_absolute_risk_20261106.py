"""Matched absolute-risk emphasis after equal-five risk favored percentage error."""
from pathlib import Path
import sys,argparse,json,time,subprocess
import numpy as np
import torch
sys.path.insert(0,'/ai/aie1903/incoming')
import train_substantial_20261106 as base
OUT=base.BASE/'work/cell30_absolute_risk_training_20261106_v2'
base.OUT=OUT
weights=[.25,.40,.10,.10,.15]
original_terms=base.risk_terms
original_fit=base.fit
def weighted_terms(p,y,norm):
    return original_terms(p,y,norm)*torch.tensor(weights,dtype=p.dtype,device=p.device)*5
def fit(model,inputs,folder,method,seed,steps,capture,norm):
    original_trainer=base.trainer_module.Chronos2Trainer
    reorder=[]
    class SortedPointTrainer(original_trainer):
        def compute_loss(self,model,inputs,return_outputs=False,**kwargs):
            loss,output=super().compute_loss(model,inputs,return_outputs=True,**kwargs)
            raw=output.quantile_preds
            ordered=torch.sort(raw,dim=1).values
            if self.state.global_step%25==0:
                difference=(ordered[:,10]-raw[:,10]).detach()
                reorder.append(dict(step=int(self.state.global_step),median_reorder_fraction=float((difference!=0).float().mean()),max_shift=float(difference.abs().max())))
            output.quantile_preds=ordered
            return (loss,output) if return_outputs else loss
    base.trainer_module.Chronos2Trainer=SortedPointTrainer
    try:result=original_fit(model,inputs,folder,'raw_risk',seed,steps,capture,norm)
    finally:base.trainer_module.Chronos2Trainer=original_trainer
    base.joint.write(folder/'median_order_audit.json',reorder)
    return result
base.risk_terms=weighted_terms;base.fit=fit
def register():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'plan.json').exists():
        base.joint.write(OUT/'plan.json',dict(source_sha256=base.joint.sha(__file__),reference=base.REFERENCE_NAME,
          method='raw_risk_absolute',weights=weights,objective='Original quantile loss+weighted five physical-unit point risks, lambda1; sorted median used for auxiliary risk to match inference ordering repair; context576,batch32,300steps,lr1e-5',
          origins=base.ORIGINS,seeds=base.SEEDS,steps=base.STEPS,total_fits=10,
          practical_target='All five pooled reductions>=0.1% against latest published candidate, absolute errors2/3 windows',
          post_selection_development=True,independent_hidden_test=False,automatic_submission=False))
def smoke():
    register();gradient=base.risk_gradient_check();frame,y,dates=base.joint.data();o=625
    prepared,changed,norm,prior=base.prepared_pair(y,dates,o,'raw_risk_absolute');folder=OUT/'smoke';folder.mkdir(exist_ok=True)
    model=base.core.load_base();fitted=fit(model,prepared,folder,'raw_risk_absolute',42,2,[2],norm);del model,fitted;base.core.free()
    restored=base.Chronos2Pipeline.from_pretrained(folder/'step_2',local_files_only=True,device_map='cuda')
    q=base.predict(restored,y,dates,o,'raw_risk_absolute');np.testing.assert_array_equal(q,base.predict(restored,changed,dates,o,'raw_risk_absolute'))
    base.joint.write(OUT/'smoke.json',dict(status='passed',gradient_check=gradient,future_mutation_equal=True));print(json.dumps(base.joint.read(OUT/'smoke.json')))
def run(jobs):
    register();assert base.joint.read(OUT/'smoke.json')['status']=='passed'
    pending=[(o,s) for o in base.ORIGINS for s in base.SEEDS if not (OUT/f'models/raw_risk_absolute/{o}/s{s}/complete.json').exists()];active={};errors=[]
    (OUT/'job_logs').mkdir(exist_ok=True)
    def save(status):
        done=[f'{o}/s{s}' for o in base.ORIGINS for s in base.SEEDS if (OUT/f'models/raw_risk_absolute/{o}/s{s}/complete.json').exists()]
        base.joint.write(OUT/'execution_state.json',dict(status=status,total_jobs=10,completed=done,active=list(active),pending=len(pending),failures=errors))
    while pending or active:
        while pending and len(active)<jobs and not errors:
            o,s=pending.pop(0);key=f'{o}_s{s}';stream=(OUT/f'job_logs/{key}.log').open('w');p=subprocess.Popen([sys.executable,'-u',__file__,'--worker',str(o),str(s)],stdout=stream,stderr=subprocess.STDOUT);active[key]=(p,stream);print('START',key,flush=True)
        save('running')
        for key,(p,stream) in list(active.items()):
            code=p.poll()
            if code is None:continue
            stream.close();del active[key]
            if code:errors.append(dict(job=key,exit_code=code))
            print('END',key,code,flush=True)
        if errors and not active:save('failed');raise RuntimeError(str(errors))
        if pending or active:time.sleep(5)
    save('predictions_complete')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--jobs',type=int,default=4);p.add_argument('--worker',nargs=2);a=p.parse_args()
    if a.smoke:smoke()
    elif a.worker:base.worker('raw_risk_absolute',int(a.worker[0]),int(a.worker[1]))
    elif a.run:run(a.jobs)
    else:register()
