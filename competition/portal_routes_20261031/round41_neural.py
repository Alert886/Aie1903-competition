"""Refit two archived LSTM architectures on real weekday labels only."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,time,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import small_lstm as small
import legacy_lstm as legacy

ORIGINS=[576,865,1438]
SEEDS=[42,1903]

def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False))

def main(args):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    raw=pd.read_csv(args.train);padded=pd.read_csv(args.inputs)
    y=raw.iloc[:,1:].to_numpy(dtype=float);v=padded.iloc[:,1:].to_numpy(dtype=float)
    assert y.shape==(1438,30) and v.shape==(1440,30);np.testing.assert_array_equal(y,v[:1438])
    assert (pd.to_datetime(raw.iloc[:,0]).dt.dayofweek<5).all()
    dates=pd.date_range(pd.to_datetime(raw.iloc[0,0]),periods=1440+289,freq='5min')
    all_records=[]
    for family in ['simple','legacy_multiscale']:
        for seed in SEEDS:
            for cutoff in ORIGINS:
                forecast_origin=1440 if cutoff==1438 else cutoff
                folder=args.out/family/f's{seed}'/str(forecast_origin);folder.mkdir(parents=True,exist_ok=True)
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed)
                t=time.perf_counter();rng=np.random.default_rng(seed)
                if family=='simple':
                    bank=small.Bank(y,dates,cutoff,1.,'cuda');bank.clock[:,2]=0
                    final=small.Bank(v,dates,forecast_origin,1.,'cuda');final.clock[:,2]=0
                    model=small.Model().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
                    for step in range(2000):
                        batch,truth=bank.batch(rng);model.train();err=(model(batch)-truth)/bank.global_scale
                        loss=.5*(err.abs().mean()+torch.sqrt(err.square().mean()+1e-8))
                        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                    pred=small.infer(model,final)
                    restored=small.Model().cuda();steps=2000;last=int(max(bank.target_ids))
                else:
                    bank=legacy.Bank(y,cutoff,'cuda');final=legacy.Bank(v,forecast_origin,'cuda')
                    model=legacy.Model(True).cuda();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
                    s1,s2=bank.loss_scale
                    for step in range(600):
                        ids=rng.integers(len(bank.origins),size=4).tolist();model.train();p=model(bank.batch(ids));truth=bank.y[ids].reshape(-1,289)
                        err=p-truth;second=(p[:,2:]-2*p[:,1:-1]+p[:,:-2])/bank.sc.repeat(4)[:,None]
                        loss=.5*(err.abs().mean()/s1+err.square().mean().sqrt()/s2)+.01*second.square().mean()
                        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                    pred=legacy.infer(model,final);restored=legacy.Model(True).cuda();steps=600;last=max(bank.origins)+288
                assert last<cutoff<=1438 and np.isfinite(pred).all() and (pred>=0).all()
                torch.save(dict(state_dict=model.state_dict(),family=family,seed=seed,train_cutoff=cutoff,forecast_origin=forecast_origin),folder/'model.pt')
                restored.load_state_dict(torch.load(folder/'model.pt',weights_only=True)['state_dict'])
                replay=small.infer(restored,final) if family=='simple' else legacy.infer(restored,final)
                np.testing.assert_array_equal(pred,replay);np.save(folder/'prediction.npy',pred)
                rec=dict(family=family,seed=seed,train_cutoff=cutoff,forecast_origin=forecast_origin,steps=steps,
                    last_training_label=last,weekday_labels_only=True,reload_equal=True,seconds=time.perf_counter()-t)
                write(folder/'complete.json',rec);all_records.append(rec);print('COMPLETE',family,seed,cutoff,round(rec['seconds'],2),flush=True)
                del bank,final,model,restored,opt;torch.cuda.empty_cache()
    write(args.out/'complete.json',dict(records=all_records,models=12,sunday_labels_received=False,
        original_weekend_indicator_fixed_to_training_value=0,legacy_calendar_phase_adjusted_to_midnight=True))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['train','inputs','out']:p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
