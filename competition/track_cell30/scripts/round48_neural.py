"""Fresh prefix-only LSTM experts. No validation labels received by a fit."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import small_lstm as small
import legacy_lstm as legacy

ROOT=Path(__file__).resolve().parent


def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False))


def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
    plan=json.loads((ROOT/'plan.json').read_text());records=[]
    for item in plan['origins']:
        o=item['origin'];path=ROOT/f'prefix_{o}.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        frame=pd.read_csv(path);y=frame.iloc[:,1:].to_numpy(float);assert y.shape==(o,30)
        dates=pd.date_range(pd.to_datetime(frame.iloc[0,0]),periods=o+289,freq='5min')
        for family in ('simple','legacy_multiscale'):
            for seed in plan['neural_seeds']:
                folder=ROOT/f'neural/{family}/s{seed}/{o}'
                if (folder/'complete.json').exists():records.append(json.loads((folder/'complete.json').read_text()));continue
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed);tick=time.perf_counter()
                if family=='legacy_multiscale' and o<144+289:
                    pred=np.load(ROOT/f'neural/simple/s{seed}/{o}/prediction.npy')
                    folder.mkdir(parents=True,exist_ok=True);np.save(folder/'prediction.npy',pred)
                    rec=dict(origin=o,seed=seed,family=family,placeholder='simple LSTM; insufficient complete training window',max_label=o-1,input_sha256=item['sha256'])
                    write(folder/'complete.json',rec);records.append(rec);continue
                if family=='simple':
                    bank=small.Bank(y,dates,o,1.,'cuda');bank.clock[:,2]=0;bank.global_scale=max(float(y.mean()),1.)
                    model=small.Model().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
                    steps=plan['simple_steps'];last=int(max(bank.target_ids))
                else:
                    bank=legacy.Bank(y,o,'cuda');model=legacy.Model(True).cuda()
                    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
                    steps=plan['legacy_steps'];last=max(bank.origins)+288
                curves=[]
                for step in range(steps):
                    model.train()
                    if family=='simple':
                        batch,truth=bank.batch(rng);e=(model(batch)-truth)/bank.global_scale
                        loss=.5*(e.abs().mean()+torch.sqrt(e.square().mean()+1e-8))
                    else:
                        ids=rng.integers(len(bank.origins),size=4).tolist();p=model(bank.batch(ids));truth=bank.y[ids].reshape(-1,289)
                        e=p-truth;s1,s2=bank.loss_scale
                        curvature=(p[:,2:]-2*p[:,1:-1]+p[:,:-2])/bank.sc.repeat(4)[:,None]
                        loss=.5*(e.abs().mean()/s1+e.square().mean().sqrt()/s2)+.01*curvature.square().mean()
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                    if (step+1)%200==0:curves.append(dict(step=step+1,loss=float(loss.detach())))
                infer=small.infer if family=='simple' else legacy.infer
                pred=infer(model,bank);assert pred.shape==(289,30) and np.isfinite(pred).all() and (pred>=0).all()
                folder.mkdir(parents=True,exist_ok=True);np.save(folder/'prediction.npy',pred)
                torch.save(dict(state_dict=model.state_dict(),origin=o,seed=seed),folder/'model.pt')
                restored=small.Model().cuda() if family=='simple' else legacy.Model(True).cuda()
                restored.load_state_dict(torch.load(folder/'model.pt',weights_only=True)['state_dict'])
                np.testing.assert_array_equal(infer(restored,bank),pred);assert last<o
                rec=dict(origin=o,family=family,seed=seed,steps=steps,max_label=last,input_sha256=item['sha256'],
                    random_initialization=True,reload_equal=True,seconds=time.perf_counter()-tick,curves=curves)
                write(folder/'complete.json',rec);records.append(rec);print('COMPLETE',family,seed,o,flush=True)
                del model,restored,bank,opt;torch.cuda.empty_cache()
    write(ROOT/'neural/complete.json',dict(records=records,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()))


if __name__=='__main__':main()
