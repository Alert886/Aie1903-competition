"""Shrink grid reliability toward parent and global gates, optionally by horizon/clock."""
from round19_core import *
import torch, time, argparse
from torch import nn
from round17_neural_gate import measure

class Gate(nn.Module):
    def __init__(self,parent,temporal,budget):
        super().__init__();self.budget=budget;self.temporal=temporal;k=4 if temporal else 1
        self.register_buffer('parent',torch.tensor(parent,dtype=torch.long))
        self.global_coef=nn.Parameter(torch.zeros(k,6));self.parent_coef=nn.Parameter(torch.zeros(30,k,6));self.grid_coef=nn.Parameter(torch.zeros(273,k,6))
    def forward(self,z,x):
        coef=self.global_coef[None]+self.parent_coef[self.parent]+self.grid_coef
        clock=torch.cat([torch.ones_like(x[...,-1:]),x[...,-4:-1]],-1) if self.temporal else torch.ones_like(x[...,-1:])
        logits=torch.einsum('tcj,cjk->tck',clock,coef)
        return self.budget*(logits.tanh()*z).mean(-1)
    def penalty(self):
        return .1*self.global_coef.square().mean()+self.parent_coef.square().mean()+4*self.grid_coef.square().mean()

def risk(r,objective):
    if objective.startswith('four'):
        q=r[[0,1,3,4]]
        value=q.mean() if objective=='four_mean' else torch.logsumexp(30*(q-1),0)/30+.2*q.mean()
        return value+.05*r[2]+10*torch.relu(r[2]-1.01).square()
    if objective=='balanced':return r.mean()+20*torch.relu(r-1.002).square().sum()
    return torch.logsumexp(30*(r-1),0)/30+.2*r.mean()

def run(kind,penalty,budget,objective):
    torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    d=Data();aa={o:load(o) for o in ALL};zz={o:basis(a) for o,a in aa.items()};xx={o:features(d,o,a) for o,a in aa.items()}
    mapping=pd.read_csv(ROOT/'data/grid273/grid_cell_membership.csv').set_index('grid_id')
    parent=[int(mapping.loc[g,'cell_id'].split('_')[1])-1 for g in d.columns]
    name=f'hier_{kind}_p{penalty}_b{budget}_{objective}';folder=OUT/'models'/name;folder.mkdir(parents=True,exist_ok=True)
    outputs={k:{} for k in ['direct','guarded']};records=[];tensor=lambda a:torch.tensor(a,device='cuda',dtype=torch.float32)
    start=time.monotonic()
    for o in ALL:
        active=support(o)
        if not active.any():
            for ps in outputs.values():ps[o]=aa[o]['b'].copy()
            continue
        pack=mature(d,aa,zz,xx,o);tt=pack['t'];unique=np.unique(tt);cut=unique[-max(24,len(unique)//3)]
        train=tt<cut;valid=~train;y,b,z,x=[tensor(pack[k]) for k in ['y','b','z','x']]
        valid_risk=measure(y[valid],b[valid],tt[valid])
        def fit(mask,steps,validation):
            model=Gate(parent,kind=='temporal',budget).cuda();opt=torch.optim.Adam(model.parameters(),lr=.025)
            score=measure(y[mask],b[mask],tt[mask]);curve=[]
            for step in range(1,steps+1):
                opt.zero_grad(set_to_none=True);pred=(b[mask]*(1+model(z[mask],x[mask]))).clamp_min(1)
                ratios=score(pred);loss=risk(ratios,objective)+penalty*model.penalty();assert torch.isfinite(loss)
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                if validation and step in [80,200]:
                    with torch.no_grad():r=valid_risk((b[valid]*(1+model(z[valid],x[valid]))).clamp_min(1))
                    curve.append(dict(step=step,ratios=r.cpu().tolist(),selection=float(risk(r,objective))))
            return model,curve
        _,curve=fit(train,200,True);chosen=min(curve,key=lambda r:r['selection'])
        m,_=fit(np.ones(len(tt),bool),chosen['step'],False)
        with torch.no_grad():delta=m(tensor(zz[o]),tensor(xx[o])).double().cpu().numpy()
        delta[~active]=0;p=np.maximum(aa[o]['b']*(1+delta),1)
        ratio=np.array(chosen['ratios']);accepted=bool(ratio.mean()<1 and (ratio<1).sum()>=4 and ratio.max()<=1.02)
        outputs['direct'][o]=p;outputs['guarded'][o]=p if accepted else aa[o]['b'].copy()
        dest=folder/f'gate_{o}.pt';torch.save(dict(state_dict=m.state_dict(),parent=parent,temporal=kind=='temporal',budget=budget),dest)
        ck=torch.load(dest,weights_only=True);fresh=Gate(ck['parent'],ck['temporal'],ck['budget']).cuda();fresh.load_state_dict(ck['state_dict'])
        with torch.no_grad():again=fresh(tensor(zz[o]),tensor(xx[o])).double().cpu().numpy()
        np.testing.assert_array_equal(again[active],delta[active])
        records.append(dict(origin=o,last_label=int(tt.max()),inner_cut=int(cut),chosen=chosen,curve=curve,guard_accepted=accepted,reload_exact=True))
        print('FIT19',name,o,chosen,flush=True)
    for mode,ps in outputs.items():save(name+'_'+mode,ps,aa,kind=kind,penalty=penalty,budget=budget,objective=objective,mode=mode,records=records,seconds=time.monotonic()-start,source=sha(__file__))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--four',action='store_true');args=parser.parse_args()
    for kind in ['grid','temporal']:
        for penalty in [.01,.1]:
            for objective in (['four_mean','four_minimax'] if args.four else ['balanced','minimax']):run(kind,penalty,.5,objective)
