"""Causal, low-capacity Toto quantile/confidence gate with risk constraints."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from round09_gate import *
import torch, time, copy
from torch import nn

def runtime(seed):
    np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False

class Gate(nn.Module):
    def __init__(self,n,kind):
        super().__init__()
        self.net=nn.Linear(n,5) if kind=='linear' else nn.Sequential(nn.Linear(n,16),nn.Tanh(),nn.Linear(16,5))
        last=self.net if kind=='linear' else self.net[-1]
        nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
        self.kind=kind
    def forward(self,x,b,q,m,ablate=False):
        z=self.net(x)
        # Confidence and quantile are separate. The existing MAPE expert only
        # competes for low-flow cases; the gate can reject it at any flow.
        gate=torch.sigmoid(z[...,0]-2.5-2*torch.log1p(b/1000))
        expert=(torch.softmax(z[...,2:5]+torch.tensor([-1.,1.,-1.],device=x.device),-1)*q).sum(-1)
        # Neutral initialization: retain the balanced model until past errors
        # support a signed correction to its Toto quantile component.
        trust=.75*torch.tanh(z[...,1])
        regular=b+trust*torch.maximum(torch.minimum(expert-b,.5*b),-.5*b)
        return regular+gate*(m-regular)

def score_function(y,b,ts):
    _,ix,n=np.unique(ts,return_inverse=True,return_counts=True)
    w=torch.tensor(1/n[ix],device='cuda',dtype=torch.float32)[:,None].expand_as(y)
    masks=[y>0,y>=1e4,y>=1e5]
    def metrics_t(p):
        e=p-y;ae=e.abs();v=[(w*ae).sum()/w.sum(),((w*e.square()).sum()/w.sum()).sqrt()]
        for mask in masks:
            ww=w*mask;v.append(100*(ww*ae/y.clamp_min(1e-6)).sum()/ww.sum().clamp_min(1))
        return torch.stack(v)
    scale=metrics_t(b).detach()
    return lambda p:metrics_t(p)/scale

def train(kind,seed,penalty,ablation='none'):
    runtime(seed);started=time.time();d=Data();aa={o:load(o) for o in ALL};outputs={};records=[]
    name=f'tail_{kind}_s{seed}_p{penalty}_{ablation}';folder=OUT/'learned'/name;folder.mkdir(parents=True,exist_ok=True)
    tensor=lambda a:torch.tensor(a,device='cuda',dtype=torch.float32)
    for o in ALL:
        prior=[s for s in ORIGINS if s<o]
        if not prior:outputs[o]=aa[o]['b'];records.append(dict(origin=o,fit=False));continue
        pack={k:[] for k in ['x','b','q','m']};ys=[];times=[];leads=[]
        for s in prior:
            n=min(289,o-s);a=aa[s]
            for k in pack:pack[k].append(a[k][:n] if k!='q' else a[k][[2,4,6],:n].transpose(1,2,0))
            ys.append(d.values[s:s+n]);times.extend(range(s,s+n));leads.extend(range(n))
        pack={k:np.concatenate(v) for k,v in pack.items()};y=np.concatenate(ys);ts=np.array(times)
        if ablation=='no_toto_features':pack['x'][...,5:13]=0
        if ablation=='no_history':pack['x'][...,16:]=0
        unique=np.unique(ts);split=unique[-max(24,len(unique)//3)];tr=ts<split;va=~tr
        mu=pack['x'][tr].mean((0,1));sd=pack['x'][tr].std((0,1)).clip(.1)
        # Fixed prefix normalization is reused for final refit; no validation leakage.
        pack['x']=(pack['x']-mu)/sd
        gpu={k:tensor(v) for k,v in pack.items()};yg=tensor(y)
        def fit(mask,steps,validate=False):
            runtime(seed);model=Gate(pack['x'].shape[-1],kind).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.03)
            inputs=[v[mask] for v in gpu.values()];score=score_function(yg[mask],gpu['b'][mask],ts[mask])
            if validate:valid_inputs=[v[va] for v in gpu.values()];valid_score=score_function(yg[va],gpu['b'][va],ts[va])
            dual=torch.zeros(5,device='cuda');trace=[]
            for step in range(1,steps+1):
                opt.zero_grad();p=model(*inputs);r=score(p)
                # Constraint every metric, not just mean. Dual multipliers grow
                # on actual violations; modest quadratic term stabilizes updates.
                violation=r-1
                loss=r.mean()+(dual*violation).sum()+penalty*torch.relu(violation).square().sum()
                assert torch.isfinite(loss)
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                with torch.no_grad():dual.add_(.05*violation.detach()).clamp_(0,penalty)
                if validate and step in [100,300,600]:
                    with torch.no_grad():rr=valid_score(model(*valid_inputs)).cpu().numpy()
                    trace.append(dict(step=step,ratios=rr.tolist(),acceptable=bool((rr<1).sum()>=4 and rr.mean()<1 and rr.max()<=1.01),five=bool((rr<1).all())))
            return model,trace
        _,trace=fit(tr,600,True)
        accepted=[r for r in trace if r['acceptable']]
        best=min(accepted,key=lambda r:(not r['five'],np.mean(r['ratios']))) if accepted else None
        # Save unguarded 300-step output as diagnostic, not quietly promoted.
        steps=best['step'] if best else 300
        model,_=fit(np.ones(len(ts),bool),steps)
        current=aa[o];xnew=current['x'].copy()
        if ablation=='no_toto_features':xnew[...,5:13]=0
        if ablation=='no_history':xnew[...,16:]=0
        args=[tensor((xnew-mu)/sd),tensor(current['b']),tensor(current['q'][[2,4,6]].transpose(1,2,0)),tensor(current['m'])]
        with torch.no_grad():pred=model(*args).double().cpu().numpy()
        support=np.isin(np.arange(289),leads);pred[~support]=current['b'][~support]
        np.save(folder/f'unguarded_{o}.npy',pred)
        outputs[o]=pred if best else current['b']
        torch.save(dict(state_dict=model.state_dict(),kind=kind,mu=mu.tolist(),sd=sd.tolist(),features=pack['x'].shape[-1],steps=steps,accepted=best is not None,ablation=ablation),folder/f'gate_{o}.pt')
        fresh=Gate(pack['x'].shape[-1],kind).cuda();fresh.load_state_dict(torch.load(folder/f'gate_{o}.pt',weights_only=True)['state_dict'])
        with torch.no_grad():replay=fresh(*args).double().cpu().numpy()
        np.testing.assert_array_equal(replay[support],pred[support])
        assert ts.max()<o
        records.append(dict(origin=o,last_fit_label=int(ts.max()),inner_split=int(split),trace=trace,chosen=best,reload_exact=True))
        print('GATE09',name,o,'chosen',best,flush=True)
    for o,p in outputs.items():np.save(folder/f'prediction_{o}.npy',p)
    unguarded={o:np.load(folder/f'unguarded_{o}.npy') if o!=576 else aa[o]['b'] for o in ALL}
    result=dict(name=name,guarded=assess(outputs),unguarded=assess(unguarded),records=records,seconds=time.time()-started,seed=seed,source=sha(__file__),exposed_history=True)
    write(folder/'result.json',result);print('RESULT09',name,result['guarded']['comparison'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--kind',default='linear',choices=['linear','mlp']);parser.add_argument('--seed',type=int,default=42);parser.add_argument('--penalty',type=int,default=20);parser.add_argument('--ablation',default='none',choices=['none','no_toto_features','no_history']);a=parser.parse_args()
    train(a.kind,a.seed,a.penalty,a.ablation)
