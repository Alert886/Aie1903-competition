"""Equal-update-count scratch LSTM experiments; no foundation values in training."""
from pathlib import Path
import argparse,hashlib,json,time,gc,sys
import numpy as np
import torch
from dataclasses import replace
from research.common import ROOT,BASE,BUDGET,REFERENCE,Data,Budget,read_json,write_json,sha,code_hash,seed_all,sync,metrics
from research.model import Config,Forecaster,loss_fn
from research.data import Bank
from research.train import infer
from blend_ops import evaluate,rank_key,transform
OUT=ROOT/'runs/steps'
DEV=[720,864,1008]

def source_hash():return hashlib.sha256((code_hash()+sha(__file__)+sha(ROOT/'blend_ops.py')+sha(ROOT/'training_plan.json')).encode()).hexdigest()
def folder(cfg,origin):return OUT/cfg.name/f'seed{cfg.seed}'/str(origin)
def snapshot(cfg,origin,step):return folder(cfg,origin)/f'step{step:04}.pt'
def predpath(cfg,origin,step):return folder(cfg,origin)/f'prediction{step:04}.npy'
def get_configs():
    p=read_json(ROOT/'training_plan.json')
    return [Config(**{**p['common'],**c}) for c in p['configurations']]

def train_steps(data,cfg,origin,checkpoints,budget):
    dest=folder(cfg,origin);dest.mkdir(parents=True,exist_ok=True)
    identity={'config':cfg.to_dict(),'data':data.fingerprint,'origin':origin,'code_sha256':source_hash(),'checkpoints':checkpoints}
    if (dest/'complete.json').exists():
        old=read_json(dest/'complete.json');assert old['identity']==identity
        return
    if (dest/'meta.json').exists():assert read_json(dest/'meta.json')['identity']==identity
    else:write_json(dest/'meta.json',{'identity':identity})
    # A failed run restarts deterministically from random weights; no silent resume with a different sampler.
    seed_all(cfg.seed);torch.set_num_threads(4)
    bank=Bank(data,origin,cfg,'cuda');model=Forecaster(cfg).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter();rows=[];step=0;epoch=0;losses=[]
    while step<max(checkpoints):
        epoch+=1;gen=torch.Generator(device='cuda').manual_seed(cfg.seed+epoch)
        indices=torch.randperm(bank.size,device='cuda',generator=gen)
        for offset in range(0,bank.size,cfg.batch_size):
            budget.check();model.train();b=bank.batch(indices[offset:offset+cfg.batch_size]);opt.zero_grad(set_to_none=True)
            encoded=model(b);loss=loss_fn(encoded.float(),b,cfg,bank.scales)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            step+=1;losses.append(float(loss.detach()))
            if step in checkpoints:
                saved={'identity':identity,'config':cfg.to_dict(),'origin':origin,'step':step,'scaler':bank.scaler,
                    'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'code_sha256':source_hash()}
                torch.save(saved,snapshot(cfg,origin,step))
                p=infer(model,bank);np.save(predpath(cfg,origin,step),p)
                sync('cuda');row={'step':step,'epoch_fraction':step/np.ceil(bank.size/cfg.batch_size),'mean_train_loss':float(np.mean(losses)),
                    'elapsed_seconds':time.perf_counter()-start,'parameters':sum(x.numel() for x in model.parameters()),
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
                if origin in DEV:row['scores']=metrics(data.values[origin:origin+289],p)
                rows.append(row);losses=[];write_json(dest/'history.json',rows)
                print(cfg.name,cfg.seed,origin,'step',step,'seconds',round(row['elapsed_seconds'],1),flush=True)
            if step>=max(checkpoints):break
    write_json(dest/'complete.json',{'identity':identity,'rows':rows,'samples':bank.size,'seconds':time.perf_counter()-start})
    del bank,model,opt;gc.collect();torch.cuda.empty_cache()

def references(data,origins):
    manifest=read_json(REFERENCE/'manifest.json');assert manifest['data']==data.fingerprint
    arrays={}
    for o in origins:
        p=REFERENCE/f'fusion_{o}.npy';assert sha(p)==manifest['files'][p.name];arrays[o]=np.load(p)
    return arrays

class CappedBudget:
    def __init__(self,stage):self.budget=Budget(BUDGET,stage);self.limit=4*3600
    def __enter__(self):
        initial=ROOT/'runs/budget_start.json'
        if not initial.exists():write_json(initial,{'charged_seconds':sum(read_json(BUDGET)['charged_seconds'].values())})
        self.initial=read_json(initial)['charged_seconds'];self.budget.__enter__();return self
    def check(self):
        self.budget.check()
        if sum(self.budget.state['charged_seconds'].values())-self.initial>self.limit:raise TimeoutError('New-stage 4-hour cap')
    def __exit__(self,*args):return self.budget.__exit__(*args)

def screen():
    data=Data();plan=read_json(ROOT/'training_plan.json');OUT.mkdir(parents=True,exist_ok=True)
    registration={'plan':plan,'source_sha256':source_hash(),'data':data.fingerprint,'previous_screen_sha256':sha(ROOT/'runs/prediction_screen/screening.json')}
    if (OUT/'registration.json').exists():assert read_json(OUT/'registration.json')==registration
    else:write_json(OUT/'registration.json',registration)
    if (OUT/'screening.json').exists():return
    with CappedBudget('search') as budget:
        for cfg in get_configs():
            for origin in DEV:train_steps(data,cfg,origin,plan['optimizer_checkpoints'],budget)
    foundation=references(data,DEV);rows=[]
    for cfg in get_configs():
        for steps in plan['optimizer_checkpoints']:
            lstm={o:np.load(predpath(cfg,o,steps)) for o in DEV}
            for mode in plan['blend_modes']:
                for weight in plan['weights']:
                    row=evaluate(data,foundation,lstm,mode,weight,DEV)
                    row.update(source='steps',config=cfg.to_dict(),steps=steps,seeds=[42]);rows.append(row)
    rows.sort(key=rank_key);write_json(OUT/'screening.json',rows)
    print('SCREEN_COMPLETE',[(r['config']['name'],r['steps'],r['mode'],r['weight'],r['worst_origin_ratio'],r['strict_pass']) for r in rows[:5]],flush=True)

def stability():
    data=Data();plan=read_json(ROOT/'training_plan.json');rows=read_json(OUT/'screening.json');chosen=[];seen=set()
    for r in rows:
        key=r['config']['name']  # At most one update count per configuration in confirmation.
        if r['strict_pass'] and key not in seen:chosen.append(r);seen.add(key)
        if len(chosen)==2:break
    if (OUT/'candidates.json').exists():return
    with CappedBudget('stability') as budget:
        for r in chosen:
            for seed in plan['confirmation_seeds']:
                cfg=Config(**{**r['config'],'seed':seed})
                for o in DEV:train_steps(data,cfg,o,[r['steps']],budget)
    foundation=references(data,DEV);candidates=[]
    for r in chosen:
        lstm={o:np.mean([np.load(predpath(Config(**{**r['config'],'seed':s}),o,r['steps'])) for s in [42,1903,2026]],axis=0) for o in DEV}
        for mode in plan['blend_modes']:
            for weight in plan['weights']:
                row=evaluate(data,foundation,lstm,mode,weight,DEV)
                row.update(source='steps',config=r['config'],steps=r['steps'],seeds=[42,1903,2026]);candidates.append(row)
    candidates.extend(read_json(ROOT/'runs/prediction_screen/screening.json'))
    candidates.sort(key=rank_key);write_json(OUT/'candidates.json',candidates)
    qualifiers=[r for r in candidates if r['strict_pass']]
    assert qualifiers,'No qualifying mixture; retain foundation'
    frozen={'selected':qualifiers[0],'source_sha256':source_hash(),'data':data.fingerprint,'created_at':time.time(),
        'selection_origins':DEV,'expanded_origins':[576,1152],'selection_uses_expansion':False,'all_history_exposed':True,
        'evidence':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'protocol.json',ROOT/'training_plan.json',OUT/'registration.json',OUT/'screening.json',OUT/'candidates.json',ROOT/'runs/prediction_screen/registered.json',ROOT/'runs/prediction_screen/screening.json']}}
    write_json(OUT/'frozen.json',frozen);print('FROZEN',json.dumps(frozen['selected']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['screen','stability']);a=p.parse_args()
    {'screen':screen,'stability':stability}[a.command]()
