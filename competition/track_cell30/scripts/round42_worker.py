"""Weekday-only experts for three disjoint forward windows; no Sunday input."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,time
from pathlib import Path
sys.path.insert(0,'/root/aie1903_round41')
import small_lstm as small
import numpy as np
import pandas as pd
import torch
from torch import nn

OUT=Path('/root/aie1903_round42')
ORIGINS=[432,721,1010,1438]

def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,allow_nan=False))

def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    frame=pd.read_csv('/root/aie1903_round41/weekday_train.csv')
    assert len(frame)==1438 and (pd.to_datetime(frame.iloc[:,0]).dt.dayofweek<5).all()
    y=frame.iloc[:,1:].to_numpy(float);dates=pd.date_range(pd.to_datetime(frame.iloc[0,0]),periods=1438+289,freq='5min')
    for o in ORIGINS:
        for seed in (42,1903):
            folder=OUT/'lstm'/str(o)/str(seed);folder.mkdir(parents=True,exist_ok=True)
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
            bank=small.Bank(y,dates,o,1.,'cuda');bank.clock[:,2]=0
            model=small.Model().cuda();start=time.perf_counter();curves=[]
            reuse=o==1438
            if reuse:
                old=Path(f'/root/aie1903_round41/neural/simple/s{seed}/1440/model.pt')
                ckpt=torch.load(old,weights_only=True);assert ckpt['train_cutoff']==1438
                model.load_state_dict(ckpt['state_dict'])
            else:
                opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
                for step in range(2000):
                    batch,truth=bank.batch(rng);model.train();e=(model(batch)-truth)/bank.global_scale
                    loss=.5*(e.abs().mean()+torch.sqrt(e.square().mean()+1e-8))
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                    if (step+1)%500==0:curves.append(dict(step=step+1,loss=float(loss.detach())))
                del opt
            pred=small.infer(model,bank);assert pred.shape==(289,30) and np.isfinite(pred).all()
            torch.save(dict(state_dict=model.state_dict(),origin=o,seed=seed,scale=bank.scale.tolist()),folder/'model.pt')
            restore=small.Model().cuda();restore.load_state_dict(torch.load(folder/'model.pt',weights_only=True)['state_dict'])
            np.testing.assert_array_equal(small.infer(restore,bank),pred)
            changed=y.copy();changed[o:]=1e12;other=small.Bank(changed,dates,o,1.,'cuda');other.clock[:,2]=0
            np.testing.assert_array_equal(small.infer(restore,other),pred)
            np.save(folder/'prediction.npy',pred)
            write(folder/'complete.json',dict(origin=o,seed=seed,train_cutoff=o,last_training_label=int(max(bank.target_ids)),
                steps=2000,reused_weekday_checkpoint=reuse,reload_equal=True,future_mutation_equal=True,curves=curves,seconds=time.perf_counter()-start))
            print('LSTM_COMPLETE',o,seed,flush=True);del bank,other,model,restore;torch.cuda.empty_cache()
    from timestral import TimestralForecaster
    model=TimestralForecaster.from_pretrained('/root/aie1903_round34/models/timestral',device='cuda',local_files_only=True)
    for o in ORIGINS:
        phase=np.arange(o+289)*2*np.pi/288;clock=np.stack([np.sin(phase),np.cos(phase)]).astype('float32')
        with torch.inference_mode():r=model.forecast(y[:o].T.astype('float32')[None],prediction_length=289,known_covariates=clock[None])
        q=r.quantiles.detach().float().cpu().numpy().reshape(30,289,-1).transpose(2,1,0)
        q=np.sort(np.maximum(q,0),axis=0);assert np.isfinite(q).all()
        folder=OUT/'timestral'/str(o);folder.mkdir(parents=True,exist_ok=True);np.save(folder/'quantiles.npy',q)
        write(folder/'complete.json',dict(origin=o,levels=list(map(float,r.quantile_levels)),weekday_inputs_only=True))
        print('TIMESTRAL_COMPLETE',o,flush=True)
    write(OUT/'complete.json',dict(origins=ORIGINS,new_lstm_runs=6,reused_lstm_runs=2,sunday_read=False,torch=torch.__version__))

if __name__=='__main__':main()
