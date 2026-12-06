"""R36 weekend adapter: paired equal/reweighted LSTM heads, no external teacher.

The LSTM is trained from random initialization on weekday targets, then its
encoder and cell embeddings are frozen. Two cloned heads receive equal versus
4x weekend target sampling. Their difference is used by the separate exporter.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,time,json,hashlib
from pathlib import Path
sys.path.insert(0,'/root/aie1903_round41')
import small_lstm as small
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT=Path('/root/aie1903_round44')
SEEDS=(42,1903,2026)
ORIGINS=(1439,1728)
BASE_STEPS=2000
ADAPT_STEPS=500

def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False))

class Bank:
    """Same small LSTM tensors, frozen weekday scalers across paired branches."""
    batch=small.Bank.batch
    forecast_batch=small.Bank.forecast_batch
    def __init__(self,values,dates,origin,mode,device='cuda'):
        self.origin=origin;self.device=device;self.prefix=np.ascontiguousarray(values[:origin]).copy()
        dates=pd.DatetimeIndex(dates);weekend=(dates[:origin].dayofweek>=5)
        self.scale=np.maximum(self.prefix[~weekend].mean(0),1.)
        self.global_scale=max(float(self.prefix[~weekend].mean()),1.)
        phase=(dates.hour*60+dates.minute).to_numpy()*2*np.pi/1440
        # No unidentifiable weekend bit: the explicitly separate branch encodes adaptation.
        clock=np.stack([np.sin(phase),np.cos(phase),np.zeros(len(dates))],-1).astype('float32')
        z=np.log1p(self.prefix/self.scale)
        x=np.stack([z,np.broadcast_to(clock[:origin,0,None],z.shape),np.broadcast_to(clock[:origin,1,None],z.shape)],-1).astype('float32')
        ids=np.arange(48,origin);weights=np.ones(origin)
        if mode=='weekday':weights[weekend]=0
        elif mode=='weekend':weights[weekend]=4
        else:assert mode=='equal'
        self.target_ids=ids[weights[ids]>0];self.probabilities=weights[self.target_ids]/weights[self.target_ids].sum()
        self.weekend_sampling_mass=float(self.probabilities[weekend[self.target_ids]].sum())
        self.x=torch.tensor(x,device=device);self.truth=torch.tensor(self.prefix,dtype=torch.float32,device=device)
        self.sc=torch.tensor(self.scale,dtype=torch.float32,device=device);self.clock=torch.tensor(clock,device=device)

def train_steps(model,bank,steps,seed,adapt=False,anchor=None):
    rng=np.random.default_rng(seed)
    if adapt:
        for p in model.parameters():p.requires_grad_(False)
        for p in model.head.parameters():p.requires_grad_(True)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4 if adapt else 1e-3,weight_decay=1e-3)
    curves=[]
    for step in range(steps):
        batch,truth=bank.batch(rng);model.train();error=(model(batch)-truth)/bank.global_scale
        objective=.5*(error.abs().mean()+torch.sqrt(error.square().mean()+1e-8))
        penalty=torch.zeros((),device='cuda')
        if adapt:
            denom=sum(v.square().sum() for v in anchor.values()).clamp_min(1e-8)
            penalty=.1*sum((p-anchor[n]).square().sum() for n,p in model.head.named_parameters())/denom
        loss=objective+penalty
        optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optimizer.step()
        if (step+1)%100==0:curves.append(dict(step=step+1,loss=float(loss.detach()),data_loss=float(objective.detach()),anchor_penalty=float(penalty.detach())))
    return curves

def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    table=pd.read_csv(ROOT/'cell_30_train.csv');values=table.iloc[:,1:].to_numpy(float)
    assert values.shape==(1728,30)
    dates=pd.date_range(pd.to_datetime(table.iloc[0,0]),periods=1728+289,freq='5min')
    records=[]
    for o in ORIGINS:
        for seed in SEEDS:
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);tick=time.perf_counter()
            bank=Bank(values,dates,o,'weekday');model=small.Model().cuda()
            base_curves=train_steps(model,bank,BASE_STEPS,seed)
            initial={n:v.detach().clone() for n,v in model.state_dict().items()}
            anchor={n:p.detach().clone() for n,p in model.head.named_parameters()}
            folder=ROOT/'runs'/str(o)/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
            torch.save(dict(state_dict=model.state_dict(),origin=o,seed=seed,scale=bank.scale.tolist()),folder/'weekday_base.pt')
            write(folder/'base_training.json',dict(steps=BASE_STEPS,curves=base_curves,targets='weekdays only; observed prefix history can include Sunday',seconds=time.perf_counter()-tick))
            del bank,model
            for mode in ('equal','weekend'):
                start=time.perf_counter();model=small.Model().cuda();model.load_state_dict(initial);bank=Bank(values,dates,o,mode)
                # Fixed probe before/after checks actual learning rather than only checkpoint creation.
                batch,truth=bank.batch(np.random.default_rng(9127));model.eval()
                def probe():
                    with torch.inference_mode():
                        e=(model(batch)-truth)/bank.global_scale
                        return float(.5*(e.abs().mean()+torch.sqrt(e.square().mean()+1e-8)))
                before=probe();curves=train_steps(model,bank,ADAPT_STEPS,seed+10000,True,anchor);after=probe()
                p=small.infer(model,bank);assert p.shape==(289,30) and np.isfinite(p).all() and (p>=0).all()
                path=folder/mode;path.mkdir(exist_ok=True)
                checkpoint=dict(state_dict=model.state_dict(),scale=bank.scale.tolist(),origin=o,seed=seed,mode=mode)
                torch.save(checkpoint,path/'model.pt');np.save(path/'prediction.npy',p)
                restored=small.Model().cuda();restored.load_state_dict(torch.load(path/'model.pt',weights_only=True)['state_dict'])
                np.testing.assert_array_equal(small.infer(restored,bank),p)
                changed=values.copy();changed[o:]=1e12;other=Bank(changed,dates,o,mode)
                np.testing.assert_array_equal(small.infer(restored,other),p)
                frozen=all(torch.equal(v,initial[n]) for n,v in model.state_dict().items() if not n.startswith('head.'))
                assert frozen
                rec=dict(origin=o,seed=seed,mode=mode,steps=ADAPT_STEPS,weekend_sampling_mass=bank.weekend_sampling_mass,
                    last_training_label=int(max(bank.target_ids)),probe_before=before,probe_after=after,curves=curves,
                    frozen_encoder_equal=frozen,reload_equal=True,future_mutation_equal=True,seconds=time.perf_counter()-start)
                write(path/'complete.json',rec);records.append(rec)
                print('COMPLETE',o,seed,mode,'PROBE',before,after,flush=True)
                del model,restored,bank,other;torch.cuda.empty_cache()
    write(ROOT/'complete.json',dict(records=records,base_runs=6,adapted_heads=12,seeds=list(SEEDS),
        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),data_sha256=hashlib.sha256((ROOT/'cell_30_train.csv').read_bytes()).hexdigest(),
        sunday_used_for_training=True,sunday_not_an_independent_evaluation=True,automatic_submission=False))

if __name__=='__main__':main()
