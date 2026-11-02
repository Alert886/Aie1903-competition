"""Train fixed, linear and MLP convex gates on strictly matured forecasts."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from round12_data import *
import torch,time,copy
from torch import nn

def runtime(seed):
    np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False

class Gate(nn.Module):
    def __init__(self,n,kind,budget):
        super().__init__();self.kind=kind;self.budget=budget
        if kind=='fixed':self.logits=nn.Parameter(torch.tensor([2.,0.,0.,0.,0.]))
        else:
            self.net=nn.Linear(n,5) if kind=='linear' else nn.Sequential(nn.Linear(n,16),nn.Tanh(),nn.Linear(16,5))
            last=self.net if kind=='linear' else self.net[-1];nn.init.zeros_(last.weight)
            with torch.no_grad():last.bias.copy_(torch.tensor([2.,0.,0.,0.,0.]))
    def forward(self,x):
        logits=self.logits.expand(*x.shape[:-1],5) if self.kind=='fixed' else self.net(x)
        w=torch.softmax(logits,-1)*self.budget
        return torch.cat([w[...,:1]+1-self.budget,w[...,1:]],-1)

def measure(y,b,times):
    _,ix,count=np.unique(times,return_inverse=True,return_counts=True)
    w=torch.tensor(1/count[ix],device=y.device,dtype=y.dtype)[:,None].expand_as(y)
    def scores(p):
        ae=(p-y).abs();vals=[(w*ae).sum()/w.sum(),((w*ae.square()).sum()/w.sum()).sqrt()]
        for mask in [y>0,y>=THRESHOLDS[0],y>=THRESHOLDS[1]]:
            ww=w*mask;vals.append(100*(ww*ae/y.clamp_min(1e-6)).sum()/ww.sum().clamp_min(1))
        return torch.stack(vals)
    scale=scores(b).detach().clamp_min(1e-8)
    return lambda p:scores(p)/scale

def train(kind,budget,seed,risk='equal'):
    runtime(seed);tick=time.monotonic();name=f'{kind}_b{budget}_s{seed}'+('' if risk=='equal' else '_riskbalanced');folder=OUT/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return
    d=Data();aa={o:load(o) for o in ALL};outputs={'direct':{},'guarded':{}};records=[]
    tensor=lambda a:torch.tensor(a,device='cuda',dtype=torch.float32)
    for o in ALL:
        pack=mature(d,aa,o)
        if pack is None:
            for mode in outputs:outputs[mode][o]=aa[o]['p'][...,0]
            records.append(dict(origin=o,fit=False));continue
        ts=pack['times'];unique=np.unique(ts);cut=unique[-max(24,len(unique)//3)];tr=ts<cut;va=~tr
        mu=pack['x'][tr].mean((0,1));sd=pack['x'][tr].std((0,1)).clip(.1)
        x=tensor((pack['x']-mu)/sd);p=tensor(pack['p']);y=tensor(pack['y']);smooth=torch.tensor(np.diff(ts)==1,device='cuda')
        def fit(mask,steps,validate=False):
            runtime(seed);model=Gate(x.shape[-1],kind,budget).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.02,weight_decay=.003)
            xx=x[mask];pp=p[mask];yy=y[mask];tt=ts[mask];mm=measure(yy,pp[...,0],tt)
            pair=torch.tensor(np.diff(tt)==1,device='cuda');trace=[]
            if validate:vm=measure(y[va],p[va,...,0],ts[va])
            for step in range(1,steps+1):
                opt.zero_grad();weights=model(xx);pred=(weights*pp).sum(-1);ratios=mm(pred)
                temporal=(weights[1:]-weights[:-1]).square().mean(-1)[pair].mean() if pair.any() else weights.sum()*0
                loss=ratios.mean()+.001*temporal
                if risk=='balanced':
                    violation=torch.relu(ratios-1)
                    loss=loss+5*violation.sum()+20*violation.square().sum()
                assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                if step in [20,80,160,240]:
                    row=dict(step=step,train_ratios=ratios.detach().cpu().tolist(),loss=float(loss.detach()))
                    if validate:
                        with torch.no_grad():rr=vm((model(x[va])*p[va]).sum(-1)).cpu().numpy()
                        row.update(valid_ratios=rr.tolist(),accepted=bool(rr.mean()<1 and (rr<1).sum()>=4 and rr.max()<=1.01))
                    trace.append(row)
            return model,trace
        _,trace=fit(tr,240,True);choices=[r for r in trace if r['step'] in [80,240]]
        chosen=min(choices,key=lambda r:np.mean(r['valid_ratios']));steps=chosen['step'];accepted=chosen['accepted']
        model,curve=fit(np.ones(len(ts),bool),steps);xnew=tensor((aa[o]['x']-mu)/sd)
        with torch.no_grad():weights=model(xnew).double().cpu().numpy()
        weights/=weights.sum(-1,keepdims=True);support=max(min(289,o-s) for s in ORIGINS if s<o)
        weights[support:]=0;weights[support:,...,0]=1
        assert weights.min()>=0 and weights[...,0].min()>=1-budget-1e-6
        pred=(weights*aa[o]['p']).sum(-1);outputs['direct'][o]=pred;outputs['guarded'][o]=pred if accepted else aa[o]['p'][...,0]
        np.save(folder/f'weights_{o}.npy',weights)
        checkpoint=dict(state_dict=model.state_dict(),kind=kind,budget=budget,seed=seed,mu=mu.tolist(),sd=sd.tolist(),features=x.shape[-1],steps=steps,support=support,accepted=accepted)
        torch.save(checkpoint,folder/f'gate_{o}.pt');fresh=Gate(x.shape[-1],kind,budget).cuda();fresh.load_state_dict(torch.load(folder/f'gate_{o}.pt',weights_only=True)['state_dict'])
        with torch.no_grad():replay=fresh(xnew).double().cpu().numpy()
        replay/=replay.sum(-1,keepdims=True);np.testing.assert_array_equal(weights[:support],replay[:support])
        records.append(dict(origin=o,last_label=int(ts.max()),inner_train_last=int(ts[tr].max()),inner_validation_start=int(cut),chosen=chosen,trace=trace,refit_curve=curve,
            mean_weights=weights.mean((0,1)).tolist(),weight_std=weights.std((0,1)).tolist(),support=support,reload_exact=True,parameters=sum(v.numel() for v in model.parameters())))
        print('GATE12',TRACK,kind,budget,seed,o,'steps',steps,'accepted',accepted,'seconds',round(time.monotonic()-tick,1),flush=True)
    results={}
    for mode,ps in outputs.items():
        dest=folder/mode;dest.mkdir(exist_ok=True)
        for o,pred in ps.items():np.save(dest/f'prediction_{o}.npy',pred)
        results[mode]=assess(ps)
    write(folder/'result.json',dict(track=TRACK,kind=kind,budget=budget,seed=seed,risk=risk,records=records,results=results,seconds=time.monotonic()-tick,source=sha(__file__),data=d.fingerprint,exposed_history=True))
    print('DONE12',TRACK,kind,budget,seed,{k:r['comparison'] for k,r in results.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['fixed','linear','mlp'],required=True);p.add_argument('--budget',type=float,default=.1);p.add_argument('--seed',type=int,default=42);p.add_argument('--risk',choices=['equal','balanced'],default='equal');a=p.parse_args();train(a.kind,a.budget,a.seed,a.risk)
