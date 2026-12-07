"""Dense causal training of tiny-event classification and metric-specific heads."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from experiment import HORIZON, historical_design, sha, write

FIRST=336
STRIDE=48
HEADS=('mape','mae','rmse','mask1','mask2','balanced')
FOCUS=np.array([[.3,12.,3.,1.,1.,2.], [.3,3.,14.,1.,1.,3.],
                [15.,.05,.05,.1,.1,3.], [2.,2.,1.,12.,4.,4.],
                [1.,1.,1.,4.,12.,4.]])

def build_features(values,parent,origin):
    prefix=np.ascontiguousarray(values[:origin],dtype=float)
    assert len(prefix)==origin
    base,_,_=historical_design(prefix,origin,parent,with_zip=False)
    n,g=prefix.shape
    clock=np.arange(n)%288
    extra=[]
    for width in (12,72,288):
        sub=prefix[-width:]
        for stat in (((sub>0)&(sub<=10)).mean(0), (sub>=1e6).mean(0),np.log1p(sub).std(0)):
            extra.append(np.broadcast_to(stat,(HORIZON,g)))
    small=[]
    middle=[]
    large=[]
    for tick in (origin+np.arange(HORIZON))%288:
        dist=abs(clock-tick)
        sub=prefix[np.minimum(dist,288-dist)<=6]
        small.append(((sub>0)&(sub<=10)).mean(0))
        middle.append(((sub>0)&(sub<=100)).mean(0))
        large.append((sub>=1e6).mean(0))
    extra.extend([np.array(small),np.array(middle),np.array(large)])
    for width in (1,6,24):
        extra.append(np.broadcast_to(np.log1p(prefix[-width:].mean(0)),(HORIZON,g)))
    x=np.nan_to_num(np.concatenate([base,np.stack(extra,axis=-1)],-1)).astype('f4')
    anchor=np.maximum(np.expm1(base[...,5]),1.).astype('f4')
    assert np.isfinite(x).all() and np.isfinite(anchor).all()
    return x,anchor

def cached_features(values,parent,origin,root):
    path=root/f'{origin}.npz'
    prefix_sha=__import__('hashlib').sha256(np.ascontiguousarray(values[:origin]).tobytes()).hexdigest()
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            assert str(z['prefix_sha'])==prefix_sha
            return z['x'],z['anchor']
    x,a=build_features(values,parent,origin)
    np.savez_compressed(path,x=x,anchor=a,prefix_sha=prefix_sha)
    return x,a

class Expert(nn.Module):
    def __init__(self,width,parents,embedded):
        super().__init__()
        self.embedded=embedded
        if embedded:
            self.grid=nn.Embedding(273,8)
            self.parent=nn.Embedding(parents,4)
            nn.init.normal_(self.grid.weight,std=.03)
            nn.init.normal_(self.parent.weight,std=.03)
        self.encoder=nn.Sequential(nn.Linear(width+(12 if embedded else 0),96),nn.SiLU(),
                                   nn.Dropout(.10),nn.Linear(96,96),nn.SiLU())
        self.classifier=nn.Linear(96,9)
        self.regressor=nn.Linear(96,6)
        nn.init.zeros_(self.regressor.weight)
        nn.init.zeros_(self.regressor.bias)
    def forward(self,x,grid,parent):
        if self.embedded:
            x=torch.cat([x,self.grid(grid),self.parent(parent)],-1)
        h=self.encoder(x)
        return self.classifier(h),self.regressor(h).tanh()

def predictions(anchor,action):
    log=torch.log1p(anchor)
    return torch.stack([
        torch.expm1((log+7.*action[:,0]).clamp(0.,23.)),
        anchor*(1.+.65*action[:,1]),anchor*(1.+.65*action[:,2]),
        torch.expm1((log+3.*action[:,3]).clamp(0.,23.)),
        torch.expm1((log+3.*action[:,4]).clamp(0.,23.)),
        anchor*(1.+.4*action[:,5])],1).clamp_min(1.)

def infer(model,center,scale,x,a,parent,device):
    model.eval()
    x=torch.as_tensor(x.reshape(-1,x.shape[-1]),device=device)
    a=torch.as_tensor(a.ravel(),device=device)
    grid=torch.arange(len(x),device=device)%273
    parents=torch.as_tensor(parent,device=device)[grid]
    outputs=[]
    probs=[]
    with torch.inference_mode():
        for start in range(0,len(x),16384):
            sl=slice(start,start+16384)
            logits,act=model(((x[sl]-center)/scale).clamp(-8.,8.),grid[sl],parents[sl])
            outputs.append(predictions(a[sl],act).cpu().numpy())
            probs.append(logits.softmax(-1).cpu().numpy())
    return np.concatenate(outputs).reshape(HORIZON,273,6),np.concatenate(probs).reshape(HORIZON,273,9)

def train(args,values,parent,origin,cache):
    folder=args.output/str(origin)
    folder.mkdir(parents=True)
    starts=tuple(range(FIRST,origin-47,STRIDE))
    multiplicity=np.zeros(origin)
    for start in starts:
        multiplicity[start:min(start+HORIZON,origin)]+=1.
    xx,aa,yy,ww=[],[],[],[]
    for start in starts:
        n=min(HORIZON,origin-start)
        x,a=cached_features(values,parent,start,cache)
        weight=np.exp((np.arange(start,start+n)-origin)/1152.)/multiplicity[start:start+n]
        xx.append(x[:n].reshape(-1,x.shape[-1])); aa.append(a[:n].ravel())
        yy.append(values[start:start+n].ravel()); ww.append(np.repeat(weight,273))
    x=np.concatenate(xx); a=np.concatenate(aa); y=np.concatenate(yy); w=np.concatenate(ww)
    assert len(y)>0 and starts[-1]<origin and all(s<origin for s in starts)
    future,fa=cached_features(values,parent,origin,cache)
    changed=np.vstack([values[:origin],np.full((HORIZON,273),1e12)])
    future2,fa2=build_features(changed,parent,origin)
    np.testing.assert_array_equal(future,future2); np.testing.assert_array_equal(fa,fa2)
    center=x.mean(0); scale=x.std(0).clip(.05)
    x=np.clip((x-center)/scale,-8.,8.)
    device=torch.device('cuda')
    def gpu(v,dtype=torch.float32):
        return torch.as_tensor(v,dtype=dtype,device=device)
    x,a,y,w,center,scale=map(gpu,(x,a,y,w,center,scale))
    grid=torch.arange(len(y),device=device)%273
    parents=gpu(parent,torch.long)[grid]
    classes=torch.bucketize(y,y.new_tensor([0.,1.,10.,100.,1000.,10000.,100000.,1e6]),right=False)
    inverse=torch.where(y>0,1./y.clamp_min(1e-12),0.)
    factors=torch.stack([torch.ones_like(y),torch.ones_like(y),inverse,
                         inverse*(y>=1e4),inverse*(y>=1e5)],1)
    error=(a-y).abs()
    risks=(w[:,None]*factors*error[:,None]).sum(0)/w.sum()
    risks[1]=(w*error.square()).sum()/w.sum()
    risks=risks.clamp_min(1e-8)
    oversample=1.+5.*((y>0)&(y<=10))+2.*(y>=1e6)
    sampling=w*oversample
    probability=sampling/sampling.sum()
    importance=(sampling.sum()/w.sum())/oversample
    focus=gpu(FOCUS); focus=focus/focus.sum(0)
    for variant in args.variants:
        for seed in args.seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize(); began=time.monotonic()
            model=Expert(x.shape[1],int(parent.max())+1,variant=='embedded').to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.03)
            initial=torch.cat([p.detach().flatten() for p in model.parameters()]).clone()
            log=[]
            for step in range(1,args.steps+1):
                model.train()
                chosen=torch.multinomial(probability,args.batch_size,replacement=True)
                logits,act=model(x[chosen],grid[chosen],parents[chosen])
                pred=predictions(a[chosen],act)
                e=(pred-y[chosen,None]).abs()
                f=factors[chosen]
                imp=importance[chosen]
                risk=torch.stack([(imp[:,None]*f[:,i,None]*(e.square() if i==1 else e)).mean(0)/risks[i] for i in range(5)])
                ce=(imp*F.cross_entropy(logits,classes[chosen],reduction='none')).mean()
                loss=(risk*focus).sum(0).mean()+.25*ce+.002*act.square().mean()
                if model.embedded:
                    loss=loss+.01*model.grid.weight.square().mean()+.01*model.parent.weight.square().mean()
                optimizer.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.); optimizer.step()
                if step==1 or step%100==0:
                    row=dict(step=step,loss=float(loss.detach()),classification=float(ce.detach()))
                    log.append(row); print(origin,variant,seed,row,flush=True)
                    assert np.isfinite(row['loss'])
                if step in args.checkpoints or step==args.steps:
                    stem=f'{variant}_{seed}_{step}'
                    checkpoint=folder/(stem+'.pt')
                    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                         center=center.cpu(),scale=scale.cpu(),width=x.shape[1],parents=int(parent.max())+1,
                         embedded=model.embedded,origin=origin,variant=variant,seed=seed,step=step),checkpoint)
                    pred,probs=infer(model,center,scale,future,fa,parent,device)
                    np.savez_compressed(folder/(stem+'.npz'),predictions=pred,probabilities=probs)
                    moved=float((torch.cat([p.detach().flatten() for p in model.parameters()])-initial).norm())
                    assert moved>0 and np.isfinite(pred).all() and np.isfinite(probs).all()
                    torch.cuda.synchronize()
                    write(folder/(stem+'.json'),dict(origin=origin,max_label=origin-1,starts=starts,
                        variant=variant,seed=seed,step=step,heads=HEADS,gpu=torch.cuda.get_device_name(),
                        parameter_delta_l2=moved,seconds=time.monotonic()-began,
                        peak_memory_bytes=torch.cuda.max_memory_allocated(),sampling_importance_corrected=True,
                        future_feature_mutation_equal=True,checkpoint_sha256=sha(checkpoint),
                        predictions_sha256=sha(folder/(stem+'.npz')),log=log))
            del model,optimizer
            torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--origins',type=int,nargs='+',default=[861,1150])
    p.add_argument('--variants',nargs='+',choices=('shared','embedded'),default=['shared','embedded'])
    p.add_argument('--seeds',type=int,nargs='+',default=[1903,2730])
    p.add_argument('--steps',type=int,default=600); p.add_argument('--checkpoints',type=int,nargs='+',default=[200,600])
    p.add_argument('--batch-size',type=int,default=16384)
    args=p.parse_args()
    assert torch.cuda.is_available() and 'RTX 5090' in torch.cuda.get_device_name()
    torch.set_num_threads(4)
    t=pd.read_csv(args.data/'grid_train.csv')
    m=pd.read_csv(args.data/'grid_cell_membership.csv').set_index('grid_id')
    parent,_=pd.factorize(m.loc[t.columns[1:],'cell_id'])
    values=t.iloc[:,1:].to_numpy(float)
    assert values.shape==(1728,273) and np.isfinite(values).all() and (values>=0).all()
    args.output.mkdir(parents=True,exist_ok=True)
    cache=args.output/'features'; cache.mkdir(exist_ok=True)
    plan=dict(origins=args.origins,variants=args.variants,seeds=args.seeds,steps=args.steps,
       checkpoints=args.checkpoints,batch_size=args.batch_size,data_sha256=sha(args.data/'grid_train.csv'),
       source_sha256=sha(Path(__file__)),first_start=FIRST,stride=STRIDE,focus=FOCUS.tolist(),
       development=[861,1150],retrospective=1439,retrospective_previously_explored=True)
    plan_path=args.output/'plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text())==plan
    else:
        write(plan_path,plan)
    for origin in args.origins:
        train(args,values,parent,origin,cache)

if __name__=='__main__':
    main()
