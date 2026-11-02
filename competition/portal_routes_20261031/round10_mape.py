"""Loss-aligned seasonal priors and output parameterizations; random LSTM weights."""
import os
os.environ['TRACK']='grid273';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,copy,dataclasses,gc,inspect,time,textwrap
from common import *
import scratch_core as core
import torch
from torch import nn
from torch.nn import functional as F

OUT=ROOT.parent/'round10_20261102';ORIGINS=[576,720,864,1008,1152,1439]
_INTERP={}
def linear289(x):
    key=(x.shape[-1],str(x.device),x.dtype)
    if key not in _INTERP:
        pos=np.linspace(0,x.shape[-1]-1,289);left=np.floor(pos).astype(int);right=np.minimum(left+1,x.shape[-1]-1);frac=pos-left
        mat=np.zeros((x.shape[-1],289),np.float32);np.add.at(mat,(left,np.arange(289)),1-frac);np.add.at(mat,(right,np.arange(289)),frac)
        _INTERP[key]=torch.tensor(mat,device=x.device,dtype=x.dtype)
    return x@_INTERP[key]
_source=textwrap.dedent(inspect.getsource(core.Model.forward));_scope=dict(vars(core),linear289=linear289)
exec(_source.replace("F.interpolate(raw,size=289,mode='linear',align_corners=True)",'linear289(raw)'),_scope)
forward=_scope['forward']

def risk_prior(raw,o,radius=36,prior=16):
    """Exact weighted medians, excluding zero; only raw[:o] is accessed."""
    v=raw[:o].double();values,_=torch.sort(v,dim=0);weights=torch.where(values>0,1/values.clamp_min(1),0)
    idx=(weights.cumsum(0)<weights.sum(0)[None]/2).sum(0).clamp_max(o-1)
    cells=torch.arange(v.shape[1],device=v.device);anchor=values[idx,cells]
    anchor=torch.where(weights.sum(0)>0,anchor,torch.zeros_like(anchor))
    aug=torch.cat([v,anchor[None]]);values,order=torch.sort(aug,dim=0);inverse=torch.where(values>0,1/values.clamp_min(1),0)
    phases=order%288;outputs=[]
    for h in range(0,289,24):
        target=(o+torch.arange(h,min(h+24,289),device=v.device))%288
        dist=(phases[...,None]-target).abs();dist=torch.minimum(dist,288-dist)
        window=(1-dist.double()/(radius+1)).clamp_min(0)
        window=torch.where((order==o)[...,None],float(prior),window)
        w=inverse[...,None]*window;total=w.sum(0);ix=(w.cumsum(0)<total[None]/2).sum(0).clamp_max(o)
        ans=values.T.gather(1,ix);ans=torch.where(total>0,ans,torch.zeros_like(ans));outputs.append(ans)
    return torch.cat(outputs,1).float().clamp_min(1)

class Bank(core.Bank):
    def __init__(self,d,o,cfg,arm):
        super().__init__(d,o,cfg,'cuda')
        if arm!='floor_exp':
            cache=OUT/'prior_cache'/f'{o}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
            identity=sha(ROOT/'data/grid273/grid_train.csv')
            if cache.exists():
                with np.load(cache) as f:
                    assert str(f['data_hash'])==identity and list(f['origins'])==self.origins
                    self.base=torch.tensor(f['base'],device='cuda')
            else:
                self.base=torch.stack([torch.log((risk_prior(self.raw,s)-1).clamp_min(.001)) for s in self.origins])
                np.savez_compressed(cache,base=self.base.cpu().numpy(),origins=self.origins,data_hash=identity)

class Model(core.Model):
    def __init__(self,cfg,arm):super().__init__(cfg);self.arm=arm
    def forward(self,b):
        loc=forward(self,b)['point']
        if self.arm=='anchor_softplus':
            pred=1+b['base'].exp()*F.softplus((loc-b['base']).clamp(-30,30)+.541324854612918)
        else:pred=1+loc.clamp(-12,23).exp()
        return pred

def loss(p,b):
    y=b['y'];w=b['weight']*(y>0)
    return ((p-y).abs()/y.clamp_min(1)*w).sum()/w.sum().clamp_min(1)

def infer(m,bank):
    m.eval()
    with torch.no_grad():p=m(bank.batch(predict=True)).squeeze(0).T.double().cpu().numpy()
    assert p.shape==(289,273) and np.isfinite(p).all() and (p>=1).all();return p

def train(arm,o,seed):
    torch.set_num_threads(4);core.runtime(seed);torch.use_deterministic_algorithms(True)
    cfg=core.Config(cells=273,name=arm,width=64,head='point',transform='log',peers=True,
        prior=.5 if arm=='floor_exp' else 1.,dropout=.2,lr=3e-4,windows=8 if arm=='anchor_stratified' else 4,seed=seed)
    folder=OUT/'lstm'/arm/f's{seed}'/str(o);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    tick=time.perf_counter();d=Data();bank=Bank(d,o,cfg,arm);setup=time.perf_counter()-tick
    m=Model(cfg,arm).cuda();opt=torch.optim.AdamW(m.parameters(),lr=cfg.lr,weight_decay=.03);ema=None
    steps=250 if o<1008 else 1500;curve=[];N=len(bank.origins)-1
    for step in range(1,steps+1):
        m.train()
        if arm=='anchor_stratified':
            boundaries=np.linspace(0,N,cfg.windows+1).astype(int)
            ids=torch.tensor([np.random.randint(l,max(l+1,r)) for l,r in zip(boundaries[:-1],boundaries[1:])],device='cuda')
        else:ids=torch.randint(N,(cfg.windows,),device='cuda')
        b=bank.batch(ids);opt.zero_grad(set_to_none=True);value=loss(m(b),b);assert torch.isfinite(value);value.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        if step>=50:
            if ema is None:ema=copy.deepcopy(m.state_dict())
            else:
                with torch.no_grad():
                    for k,v in m.state_dict().items():ema[k].lerp_(v,.02)
        if step in [250,750,1500]:
            current=copy.deepcopy(m.state_dict());m.load_state_dict(ema);p=infer(m,bank)
            np.save(folder/f'prediction{step}.npy',p);torch.save(dict(state_dict=m.state_dict(),config=dataclasses.asdict(cfg),arm=arm,origin=o,step=step),folder/f'step{step}.pt')
            fresh=Model(cfg,arm).cuda();fresh.load_state_dict(torch.load(folder/f'step{step}.pt',weights_only=True)['state_dict']);np.testing.assert_array_equal(p,infer(fresh,bank));del fresh
            m.load_state_dict(current);score=evaluate(d,o,p) if o<1728 else None
            curve.append(dict(step=step,loss=float(value.detach()),seconds=time.perf_counter()-tick,scores=score));write(folder/'curve.json',curve)
            print('LSTM10',arm,seed,o,step,score['MAPE'] if score else None,'seconds',time.perf_counter()-tick,flush=True)
    write(folder/'complete.json',dict(config=dataclasses.asdict(cfg),arm=arm,origin=o,seed=seed,steps=steps,source=sha(__file__),backbone=sha(ROOT/'scratch_core.py'),data=d.fingerprint,setup_seconds=setup,seconds=time.perf_counter()-tick,reload_exact=True,history=curve))
    del bank,m,opt,ema;gc.collect();torch.cuda.empty_cache()

def checks():
    core.runtime(42);torch.use_deterministic_algorithms(True);d=Data();raw=torch.tensor(d.values,device='cuda')
    before=risk_prior(raw,576);raw[576:]=1e12;np.testing.assert_array_equal(before.cpu(),risk_prior(raw,576).cpu())
    np.testing.assert_array_equal(before[:,0].cpu(),before[:,288].cpu())
    # Constant positive history must reproduce that same weighted median.
    np.testing.assert_array_equal(risk_prior(torch.ones((600,273),device='cuda')*7,576).cpu(),np.ones((273,289))*7)
    cfg=core.Config(cells=273,width=64,peers=True,prior=1,dropout=.2)
    bank=Bank(d,576,cfg,'anchor_softplus');m=Model(cfg,'anchor_softplus').cuda();b=bank.batch(torch.tensor([0],device='cuda'));p=m(b)
    expected=1+b['base'].exp();torch.testing.assert_close(p,expected,rtol=1e-5,atol=1e-4)
    invisible={k:v.clone() if torch.is_tensor(v) else v for k,v in b.items()};invisible['y'].masked_fill_(~b['mask'].expand_as(b['y']),1e10)
    torch.testing.assert_close(loss(p,b),loss(p,invisible),rtol=0,atol=0)
    optimizer=torch.optim.AdamW(m.parameters(),lr=.001);start=float(loss(p,b).detach())
    for _ in range(40):
        optimizer.zero_grad();v=loss(m(b),b);assert torch.isfinite(v);v.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);optimizer.step()
    end=float(loss(m(b),b).detach());assert end<start
    write(OUT/'checks.json',dict(prior_prefix_invariance=True,lag289=True,constant_prior=True,initial_anchor=True,invisible_labels=True,overfit=[start,end]))
    print('CHECKS10',start,end,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--arm',choices=['floor_exp','anchor_exp','anchor_softplus','anchor_stratified'],default='floor_exp');a.add_argument('--seed',type=int,default=42);a.add_argument('--origins',default=','.join(map(str,ORIGINS)));a.add_argument('--check',action='store_true');args=a.parse_args()
    if args.check:checks()
    else:
        for o in map(int,args.origins.split(',')):train(args.arm,o,args.seed)
