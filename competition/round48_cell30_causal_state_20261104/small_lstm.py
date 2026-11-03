"""Controlled from-scratch LSTM training with weekend-weighted target sampling.

Each example predicts one horizon with a prefix-only encoder. This allows short
Sunday history to contribute without inventing complete 289-step Sunday labels.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import argparse,json,time,hashlib,random
import numpy as np
import pandas as pd
import torch
from torch import nn

CONTEXT=48
H=289
STEPS=int(os.environ.get('AIE40_STEPS','400'))
BATCH=256
SEEDS=[42,1903]
ORIGINS=[576,1008,1439,1728]
WEEKDAY_WEIGHTS=[1.,.05,0.]


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def label(weight):return {1.:'equal',.05:'weekend_priority',0.:'weekend_only'}[weight]


class Bank:
    def __init__(self,values,dates,origin,weight,device):
        self.origin=origin;self.weight=weight;self.prefix=np.ascontiguousarray(values[:origin]).copy()
        self.dates=pd.DatetimeIndex(dates)
        weekends=(self.dates[:origin].dayofweek>=5).astype(float)
        point_weights=np.where(weekends>0,1.,weight)
        self.scale=np.maximum(np.average(self.prefix,axis=0,weights=point_weights),1.)
        self.global_scale=max(float(np.average(self.prefix.mean(1),weights=point_weights)),1.)
        phase=(self.dates.hour*60+self.dates.minute).to_numpy()*2*np.pi/1440
        clock=np.stack([np.sin(phase),np.cos(phase),(self.dates.dayofweek>=5).astype(float)],-1).astype('float32')
        normalized=np.log1p(self.prefix/self.scale)
        features=np.stack([normalized,np.broadcast_to(clock[:origin,0,None],normalized.shape),
                           np.broadcast_to(clock[:origin,1,None],normalized.shape)],-1).astype('float32')
        targets=np.arange(CONTEXT,origin)
        self.target_ids=targets[point_weights[targets]>0]
        probabilities=point_weights[self.target_ids];self.probabilities=probabilities/probabilities.sum()
        self.weekend_sampling_mass=float(self.probabilities[weekends[self.target_ids]>0].sum())
        self.max_observed_lead=int(min(H-1,max(self.target_ids)-CONTEXT))
        self.x=torch.tensor(features,device=device)
        self.truth=torch.tensor(self.prefix,dtype=torch.float32,device=device)
        self.sc=torch.tensor(self.scale,dtype=torch.float32,device=device)
        self.clock=torch.tensor(clock,dtype=torch.float32,device=device)
        self.device=device

    def batch(self,rng):
        target=rng.choice(self.target_ids,BATCH,p=self.probabilities)
        max_lead=np.minimum(H-1,target-CONTEXT)
        lead=np.floor(rng.random(BATCH)*(max_lead+1)).astype(int)
        start=target-lead;cells=rng.integers(0,30,size=BATCH)
        assert np.all(start>=CONTEXT) and np.all(target<self.origin)
        rows=torch.tensor(start[:,None]-CONTEXT+np.arange(CONTEXT),device=self.device)
        c=torch.tensor(cells,device=self.device);t=torch.tensor(target,device=self.device)
        known=torch.cat([self.clock[t],torch.tensor(lead[:,None]/288,dtype=torch.float32,device=self.device)],-1)
        return (self.x[rows,c[:,None]],c,known,self.sc[c]),self.truth[t,c]

    def forecast_batch(self,left,right):
        indices=np.arange(left,right);lead=indices//30;cells=indices%30
        c=torch.tensor(cells,device=self.device)
        history=self.x[self.origin-CONTEXT:self.origin,c].permute(1,0,2)
        t=torch.tensor(self.origin+lead,device=self.device)
        known=torch.cat([self.clock[t],torch.tensor(lead[:,None]/288,dtype=torch.float32,device=self.device)],-1)
        return history,c,known,self.sc[c]


class Model(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=nn.LSTM(3,32,batch_first=True)
        self.cell=nn.Embedding(30,4)
        self.head=nn.Sequential(nn.Linear(40,32),nn.Tanh(),nn.Linear(32,1),nn.Softplus())
    def forward(self,batch):
        history,cells,known,scale=batch
        _,(hidden,_)=self.encoder(history)
        x=torch.cat([hidden[-1],self.cell(cells),known],-1)
        return self.head(x)[:,0]*scale


def infer(model,bank):
    model.eval();chunks=[]
    with torch.inference_mode():
        for left in range(0,H*30,512):chunks.append(model(bank.forecast_batch(left,min(left+512,H*30))).double().cpu().numpy())
    return np.concatenate(chunks).reshape(H,30)


def train(args):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
    table=pd.read_csv(args.data);values=table.iloc[:,1:].to_numpy(dtype=float)
    assert values.shape==(1728,30)
    dates=pd.date_range(pd.to_datetime(table.iloc[0,0]),periods=1728+H,freq='5min')
    runs=[(weight,seed,o) for weight in WEEKDAY_WEIGHTS for seed in SEEDS for o in ORIGINS]
    runs.extend([(.05,seed,146) for seed in SEEDS])
    identity=dict(context=CONTEXT,horizon=H,steps=STEPS,batch=BATCH,seeds=SEEDS,weekday_weights=WEEKDAY_WEIGHTS,
        origins=ORIGINS,extra_causal_sunday_origin=146,extra_sunday_scored_steps=144,
        sampling='target timestamp weekend weight 1, weekday weight as configured; uniform cell; random valid lead 0..288',
        lead_rule='input ends strictly before target; target < forecast origin; partial Sunday horizons are not invented',
        model='shared 32-unit LSTM, cell embedding4, lead/time/weekend conditioned decoder',
        objective='equal raw MAE and RMSE normalized by prefix weighted mean traffic; AdamW lr 1e-3 wd 1e-3; clip1',
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        pretrained=False,external_predictions_used=False,official_scores_used=False,automatic_submission=False)
    if (args.out/'protocol.json').exists():assert json.loads((args.out/'protocol.json').read_text())==identity
    else:write(args.out/'protocol.json',identity)
    for weight,seed,o in runs:
        folder=args.out/label(weight)/f's{seed}'/str(o);folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():continue
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);np.random.seed(seed)
        rng=np.random.default_rng(seed);bank=Bank(values,dates,o,weight,'cuda');model=Model().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3);curves=[]
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        for step in range(1,STEPS+1):
            batch,truth=bank.batch(rng);model.train();pred=model(batch);error=(pred-truth)/bank.global_scale
            loss=.5*(error.abs().mean()+torch.sqrt(error.square().mean()+1e-8))
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if step%100==0:curves.append(dict(step=step,loss=float(loss.detach())))
        p=infer(model,bank);assert p.shape==(289,30) and np.isfinite(p).all() and (p>=0).all()
        np.save(folder/'prediction.npy',p)
        torch.save(dict(state_dict=model.state_dict(),origin=o,seed=seed,weekday_weight=weight,steps=STEPS,
                        scale=bank.scale.tolist()),folder/'model.pt')
        restored=Model().cuda();restored.load_state_dict(torch.load(folder/'model.pt',weights_only=True)['state_dict'])
        np.testing.assert_array_equal(infer(restored,bank),p)
        if o in [146,1008]:
            changed=values.copy();changed[o:]=1e12;other=Bank(changed,dates,o,weight,'cuda')
            np.testing.assert_array_equal(other.scale,bank.scale)
            np.testing.assert_array_equal(infer(restored,other),p);del other
        write(folder/'complete.json',dict(origin=o,seed=seed,weekday_weight=weight,
            weekend_sampling_mass=bank.weekend_sampling_mass,eligible_target_rows=len(bank.target_ids),
            max_observed_lead=bank.max_observed_lead,last_training_label=int(max(bank.target_ids)),
            seconds=time.perf_counter()-start,peak_memory_bytes=torch.cuda.max_memory_allocated(),
            parameters=sum(q.numel() for q in model.parameters()),reload_equal=True,
            future_mutation_checked=o in [146,1008],curves=curves))
        print('COMPLETE',label(weight),seed,o,round(time.perf_counter()-start,2),flush=True)
        del model,restored,bank,opt;torch.cuda.empty_cache()
    write(args.out/'complete.json',dict(runs=len(runs),torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),python=__import__('sys').version,identity=identity))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    train(p.parse_args())
