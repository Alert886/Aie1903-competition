"""Learn bounded residual corrections from strictly past out-of-fold errors.

Fusion-only model: it intentionally reads frozen expert predictions. It must
never be described as the pure, randomly initialized forecasting baseline.
"""
import argparse,copy,time
import numpy as np
import torch
from torch import nn
from common import *
from round07_state_lstm import ORIGINS,OUT
import scratch_core as core

REF=ROOT.parent/'reference'/TRACK
def prediction(kind,o):return np.load(REF/kind/f'prediction_{o}.npy')

def features(data,o):
    b=prediction('fusion',o);p=prediction('pure',o);v=data.values[:o];low,high=THRESHOLDS
    h=np.arange(289)[:,None];level=np.log1p(high)
    x=[np.log1p(b)/level,np.log1p(p)/level,np.log1p(p)-np.log1p(b),np.ones_like(b)*h/288]
    x.extend([np.broadcast_to(data.clock[o:o+289,j,None],b.shape) for j in range(2)])
    for length in [12,72,288]:
        recent=v[-length:]
        for stat in [np.log1p(recent.mean(0))/level,(recent==0).mean(0),(recent<low).mean(0)]:x.append(np.broadcast_to(stat,b.shape))
    season=seasonal(v,o);x.extend([np.log1p(season)/level,(np.log1p(season)-np.log1p(b)).clip(-5,5)])
    x=np.stack(x,-1).clip(-10,10)
    # Separate tiny-flow and regular-flow correction directions; inference uses predictions only.
    gate=1/(1+(b/low)**2)
    delta=np.stack([gate*np.clip(p-b,-b,b),(1-gate)*np.clip(p-b,-.5*b,.5*b),.1*b],-1)
    return x,delta

class Calibrator(nn.Module):
    def __init__(self,d,kind):
        super().__init__()
        self.net=nn.Linear(d,3) if kind=='linear' else nn.Sequential(nn.Linear(d,16),nn.Tanh(),nn.Linear(16,3))
        last=self.net if kind=='linear' else self.net[-1]
        nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
    def forward(self,x,b,delta):
        correction=(self.net(x).tanh()*delta).sum(-1)
        correction=torch.maximum(torch.minimum(correction,.25*b),-.25*b)
        return b+correction

def measure(y,b,times):
    _,ix,count=np.unique(times,return_inverse=True,return_counts=True)
    w=torch.tensor(1/count[ix],device='cuda',dtype=torch.float32)[:,None].expand_as(y)
    den=w.sum();masks=[y>0,y>=THRESHOLDS[0],y>=THRESHOLDS[1]]
    def scores(p):
        e=p-y;a=e.abs();r=[(w*a).sum()/den,((w*e.square()).sum()/den).sqrt()]
        for mask in masks:
            sub=w*mask;r.append((sub*a/y.clamp_min(1e-6)).sum()/sub.sum().clamp_min(1))
        return torch.stack(r)
    scale=scores(b).detach().clamp_min(1e-8)
    return lambda p:scores(p)/scale

def run(kind,seed,include_final):
    core.runtime(seed);torch.use_deterministic_algorithms(True)
    d=Data();origins=ORIGINS+([1728] if include_final else []);features_by_o={o:features(d,o) for o in origins}
    outputs={False:{},True:{}};records=[];folder=OUT/'risk_gate'/f'{kind}_s{seed}';folder.mkdir(parents=True,exist_ok=True)
    tensor=lambda a:torch.tensor(a,device='cuda',dtype=torch.float32)
    for o in origins:
        previous=[s for s in ORIGINS if s<o];base=prediction('fusion',o)
        if not previous:
            for guard in outputs:outputs[guard][o]=base
            records.append(dict(origin=o,fit=False));continue
        xs=[];bs=[];ds=[];ys=[];tt=[];leads=[]
        for s in previous:
            n=min(289,o-s);x,delta=features_by_o[s]
            xs.append(x[:n]);bs.append(prediction('fusion',s)[:n]);ds.append(delta[:n]);ys.append(d.values[s:s+n]);tt.extend(range(s,s+n));leads.extend(range(n))
        x=np.concatenate(xs);b=np.concatenate(bs);delta=np.concatenate(ds);y=np.concatenate(ys);times=np.array(tt)
        unique=np.unique(times);cut=unique[-max(24,len(unique)//3)];train=times<cut;valid=~train
        def fit_on(mask,steps,validate=False):
            core.runtime(seed)
            mu=x[mask].mean((0,1));sd=x[mask].std((0,1)).clip(.1)
            xx=tensor((x[mask]-mu)/sd);bb=tensor(b[mask]);dd=tensor(delta[mask]);yy=tensor(y[mask]);score=measure(yy,bb,times[mask])
            m=Calibrator(x.shape[-1],kind).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=.03)
            checked=[];states={}
            if validate:
                xv=tensor((x[valid]-mu)/sd);bv=tensor(b[valid]);dv=tensor(delta[valid]);sv=measure(tensor(y[valid]),bv,times[valid])
            for step in range(1,steps+1):
                opt.zero_grad();p=m(xx,bb,dd);ratios=score(p)
                loss=ratios.mean()+20*torch.relu(ratios[[0,1,3,4]]-1).square().sum()+.002*((p-bb)/(bb+1)).square().mean()
                assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                if validate and step in [50,150,300]:
                    m.eval()
                    with torch.no_grad():r=sv(m(xv,bv,dv)).cpu().numpy()
                    accepted=bool((r<1-1e-6).sum()>=4 and r.mean()<1 and r.max()<=1.01)
                    checked.append(dict(step=step,ratios=r.tolist(),accepted=accepted));m.train()
            return m,mu,sd,checked
        # Inner choice is made before any labels at the current outer origin exist.
        _,_,_,inner=fit_on(train,300,True)
        accepted=[r for r in inner if r['accepted']]
        chosen=min(accepted,key=lambda r:np.mean(r['ratios']))['step'] if accepted else 0
        for guard in outputs:
            steps=chosen if guard else 150
            if steps==0:outputs[guard][o]=base;continue
            m,mu,sd,_=fit_on(np.ones(len(times),bool),steps)
            m.eval();xnew,dnew=features_by_o[o]
            with torch.no_grad():p=m(tensor((xnew-mu)/sd),tensor(base),tensor(dnew)).double().cpu().numpy()
            p[~np.isin(np.arange(289),leads)]=base[~np.isin(np.arange(289),leads)]
            path=folder/f'{o}_guard{guard}.pt';torch.save(dict(state_dict=m.state_dict(),mu=mu.tolist(),sd=sd.tolist(),steps=steps,kind=kind,features=x.shape[-1],source=sha(__file__)),path)
            fresh=Calibrator(x.shape[-1],kind).cuda();fresh.load_state_dict(torch.load(path,weights_only=True)['state_dict']);fresh.eval()
            with torch.no_grad():replayed=fresh(tensor((xnew-mu)/sd),tensor(base),tensor(dnew)).double().cpu().numpy()
            support=np.isin(np.arange(289),leads);np.testing.assert_array_equal(p[support],replayed[support])
            outputs[guard][o]=p
        assert times.max()<o
        records.append(dict(origin=o,last_label=int(times.max()),inner_cut=int(cut),guard_steps=chosen,inner=inner))
        print('RISK07',TRACK,kind,seed,o,'guard_steps',chosen,flush=True)
    rows=[]
    for guard,ps in outputs.items():
        target=folder/f'guard{guard}';target.mkdir(exist_ok=True)
        for o,p in ps.items():
            assert p.shape==(289,CELLS) and np.isfinite(p).all() and (p>=0).all()
            np.save(target/f'prediction_{o}.npy',p)
        c=compare([evaluate(d,o,ps[o]) for o in ORIGINS],[evaluate(d,o,prediction('fusion',o)) for o in ORIGINS])
        row=dict(kind=kind,seed=seed,guard=guard,comparison=c,qualifies=qualifies(c,6),records=records,exposed_history=True)
        write(target/'result.json',row);rows.append(row);print('RISK_RESULT',TRACK,kind,seed,guard,c,flush=True)
    return rows

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--kind',choices=['linear','mlp'],default='linear');a.add_argument('--seed',type=int,default=42);a.add_argument('--final',action='store_true');args=a.parse_args()
    run(args.kind,args.seed,args.final)
