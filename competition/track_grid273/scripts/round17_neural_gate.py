"""Causal specialist gate with inner time validation and exact five risks."""
from round17_specialists import *
import torch
from torch import nn
import scratch_core as core

def feature(d,o,p,robust=False):
    b=p[...,0];v=d.values[:o];shape=b.shape
    tile=lambda x:np.broadcast_to(x,shape)
    x=[np.log1p(p[...,i])/14 for i in range(p.shape[-1])]
    for n in [12,72,288]:
        recent=v[-n:]
        x += [tile(np.log1p(recent.mean(0))/14),tile((recent==0).mean(0)),
              tile(((recent>0)&(recent<100)).mean(0))]
    a=load(o)
    x += [np.log1p(a['q'][i])/14 for i in [0,2,4,6,8]]
    x += [tile(d.clock[o:o+289,i,None]) for i in range(2)]
    x += [tile(np.arange(289)[:,None]/288)]
    if robust:
        for n in [288,o]:
            history=v[-n:];positive=history>0;count=positive.sum(0).clip(1)
            inverse=np.where(positive,1/np.maximum(history,1),0).sum(0)/count
            x += [tile(np.log1p(1/np.maximum(inverse,1e-12))/14),
                  tile(((history>0)&(history<1e4)).sum(0)/count),tile(((history>0)&(history<1e5)).sum(0)/count)]
    return np.stack(x,-1).astype('float32')

def pack(d,aa,xx,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);t=np.arange(s,s+n);keep=t>=o-1152
        rows.append((aa[s][:n][keep],xx[s][:n][keep],d.values[s:s+n][keep],t[keep]))
    return None if not rows else dict(zip(['p','x','y','t'],[np.concatenate(a) for a in zip(*rows)]))

class Gate(nn.Module):
    def __init__(self,n,e,kind,budget):
        super().__init__();self.budget=budget
        self.net=nn.Linear(n,e) if kind=='linear' else nn.Sequential(nn.Linear(n,24),nn.Tanh(),nn.Linear(24,e))
        final=self.net if kind=='linear' else self.net[-1];nn.init.zeros_(final.weight);nn.init.constant_(final.bias,-6)
        with torch.no_grad():final.bias[0]=0
    def forward(self,x):
        w=self.net(x).softmax(-1)*self.budget
        return torch.cat([w[...,:1]+1-self.budget,w[...,1:]],-1)

def feedback(d,o,aa):
    """Recent, already observed expert risks per grid; never future errors."""
    parts=[]
    for window in [72,288]:
        rows=[]
        for s in ORIGINS:
            if s>=o:continue
            n=min(289,o-s);t=np.arange(s,s+n);keep=t>=o-window
            if keep.any():rows.append((aa[s][:n][keep],d.values[s:s+n][keep],t[keep]))
        if not rows:parts.extend([np.zeros(273)]*30);continue
        p,y,t=[np.concatenate(v) for v in zip(*rows)];_,ix,count=np.unique(t,return_inverse=True,return_counts=True)
        w=(1/count[ix])[:,None];error=abs(p-y[...,None])
        for k in range(5):
            mask=np.ones_like(y,bool) if k<2 else y>0 if k==2 else y>=1e4 if k==3 else y>=1e5
            mass=(w*mask).sum(0);value=error**2 if k==1 else error if k==0 else error/np.maximum(y[...,None],1)
            loss=(w[...,None]*mask[...,None]*value).sum(0)/mass.clip(1)[:,None]
            if k==1:loss=np.sqrt(loss)
            confidence=np.minimum(mass/24,1)
            for expert in range(1,6):parts.append(np.clip(np.log1p(loss[:,expert])-np.log1p(loss[:,0]),-4,4)/4*confidence)
            parts.append(mass/window)
    return np.broadcast_to(np.stack(parts,-1),(289,273,len(parts))).copy().astype('float32')

def measure(y,b,t):
    _,ix,c=np.unique(t,return_inverse=True,return_counts=True)
    w=torch.tensor(1/c[ix],device='cuda',dtype=torch.float32)[:,None].expand_as(y)
    def scores(p):
        e=(p-y).abs();v=[(w*e).sum()/w.sum(),((w*e.square()).sum()/w.sum()).sqrt()]
        for mask in [y>0,y>=1e4,y>=1e5]:
            ww=w*mask;v.append(100*(ww*e/y.clamp_min(1)).sum()/ww.sum().clamp_min(1))
        return torch.stack(v)
    scale=scores(b).detach().clamp_min(1e-8)
    return lambda p:scores(p)/scale

def run(kind,budget,robust=False,champions=False,use_feedback=False):
    core.runtime(42);torch.use_deterministic_algorithms(True);d=Data();aa={};xx={}
    names=['round16']+[f'{task}_specialist' for task in TASKS[:5]]
    for o in ALL:
        baseline=load(o)['b'];p=[baseline]
        for task in TASKS[:5]:
            mode='fixed' if task in ['rmse','mape'] else 'regime'
            folder=OUT/'champions'/task if champions else OUT/'specialist_gate'/f'{task}_{mode}_neural'
            p.append(np.load(folder/f'prediction_{o}.npy'))
        aa[o]=np.stack(p,-1);xx[o]=feature(d,o,aa[o],robust)
        if use_feedback:xx[o]=np.concatenate([xx[o],feedback(d,o,aa)],-1)
    name=f'{kind}_b{budget}'+('_minimax_risk' if robust else '')+('_champions' if champions else '')+('_feedback' if use_feedback else '')
    folder=OUT/'neural_gate'/name;folder.mkdir(parents=True,exist_ok=True)
    records=[];outputs={'direct':{},'guarded':{}};tensor=lambda a:torch.tensor(a,device='cuda',dtype=torch.float32)
    for o in ALL:
        batch=pack(d,aa,xx,o)
        if batch is None:
            for mode in outputs:outputs[mode][o]=aa[o][...,0]
            continue
        tt=batch['t'];unique=np.unique(tt);cut=unique[-max(24,len(unique)//3)];train=tt<cut;valid=~train
        mu=batch['x'][train].mean((0,1));sd=batch['x'][train].std((0,1)).clip(.05)
        x=tensor((batch['x']-mu)/sd);p=tensor(batch['p']);y=tensor(batch['y']);test=tensor((xx[o]-mu)/sd)
        valid_score=measure(y[valid],p[valid,...,0],tt[valid])
        def fit(mask,steps,validate):
            core.runtime(42);m=Gate(x.shape[-1],p.shape[-1],kind,budget).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=.01)
            f=measure(y[mask],p[mask,...,0],tt[mask]);curve=[]
            for step in range(1,steps+1):
                opt.zero_grad(set_to_none=True);weights=m(x[mask]);pred=(weights*p[mask]).sum(-1);ratios=f(pred)
                loss=(torch.logsumexp(50*ratios,0)/50+.05*ratios.mean()) if robust else ratios.mean()+20*torch.relu(ratios-1).square().sum()
                assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
                if step in [100,300]:
                    row=dict(step=step,train_ratios=ratios.detach().cpu().tolist())
                    if validate:
                        with torch.no_grad():r=valid_score((m(x[valid])*p[valid]).sum(-1)).cpu().numpy()
                        row.update(valid_ratios=r.tolist(),accepted=bool(r.mean()<1 and (r<1).sum()>=4 and r.max()<=1.02))
                    curve.append(row)
            return m,curve
        _,curve=fit(train,300,True)
        def selection(a):
            r=np.array(a['valid_ratios'])
            return r.max()+.05*r.mean() if robust else r.mean()+20*np.square(np.maximum(r-1,0)).sum()
        chosen=min(curve,key=selection)
        m,_=fit(np.ones(len(tt),bool),chosen['step'],False)
        with torch.no_grad():weights=m(test).double().cpu().numpy()
        weights/=weights.sum(-1,keepdims=True)
        seen=np.unique(tt%288);support=np.isin((o+np.arange(289))%288,seen)
        # Set the reference expert for every grid at unsupported clock positions.
        weights[~support]=np.eye(weights.shape[-1])[0]
        pred=(weights*aa[o]).sum(-1)
        outputs['direct'][o]=pred;outputs['guarded'][o]=pred if chosen['accepted'] else aa[o][...,0]
        torch.save(dict(state_dict=m.state_dict(),mu=mu.tolist(),sd=sd.tolist(),kind=kind,budget=budget,n=x.shape[-1],e=p.shape[-1]),folder/f'gate_{o}.pt')
        np.save(folder/f'weights_{o}.npy',weights)
        fresh=Gate(x.shape[-1],p.shape[-1],kind,budget).cuda();fresh.load_state_dict(torch.load(folder/f'gate_{o}.pt',weights_only=True)['state_dict'])
        with torch.no_grad():replay=fresh(test).double().cpu().numpy()
        replay/=replay.sum(-1,keepdims=True);np.testing.assert_array_equal(replay[support],weights[support])
        records.append(dict(origin=o,chosen=chosen,curve=curve,last_label=int(tt.max()),inner_cut=int(cut),reload_exact=True))
        print('NEURAL_GATE17',kind,budget,o,chosen,flush=True)
    results={}
    for mode,ps in outputs.items():
        dest=folder/mode;dest.mkdir(exist_ok=True)
        for o,p in ps.items():np.save(dest/f'prediction_{o}.npy',p)
        results[mode]=assess(ps);csv(d,ps[1728],OUT/'submissions'/f'grid273_R17_GATE_{name}_{mode}.csv')
    write(folder/'result.json',dict(kind=kind,budget=budget,robust=robust,champions=champions,past_risk_feedback=use_feedback,names=names,records=records,results=results,source=sha(__file__)))
    print('NEURAL_GATE_COMPLETE',kind,budget,{m:r['comparison'] for m,r in results.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['linear','mlp'],default='linear');p.add_argument('--budget',type=float,default=.1);p.add_argument('--robust',action='store_true');p.add_argument('--champions',action='store_true');p.add_argument('--feedback',action='store_true');a=p.parse_args();run(a.kind,a.budget,a.robust,a.champions,a.feedback)
