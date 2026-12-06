"""Random-initialized shared LSTM using competition CSVs only.

No imported pretrained models, prediction caches, teachers or distillation.
Evaluation against previously trained models is isolated in evaluate_pure.py.
"""
import argparse, dataclasses, gc, hashlib, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'lstm_scratch'))
from lstm_lab.core import Data, metrics, sha, write_json, read_json

@dataclasses.dataclass
class Config:
    name:str='direct_log'
    lookback:int=288
    width:int=128
    layers:int=1
    patch:int=12
    transform:str='log'
    seasonal:str='none'
    quantile:float=.4
    metric_weight:float=1.
    lr:float=3e-4
    windows:int=4
    seed:int=42
    dropout:float=.1

def configurations():
    configs=[Config(name='direct_log'),Config(name='direct_log_metric025',metric_weight=.25),
      Config(name='direct_log_metric4',metric_weight=4),
      Config(name='season_log_raw',seasonal='raw'),Config(name='season_log_smooth',seasonal='smooth'),
      Config(name='season_log_smooth_metric4',seasonal='smooth',metric_weight=4),
      Config(name='season_asinh_smooth',seasonal='smooth',transform='asinh'),
      Config(name='direct_asinh',transform='asinh'),
      Config(name='direct_log_capacity',width=256,layers=2),
      Config(name='season_log_capacity',seasonal='smooth',width=256,layers=2),
      Config(name='direct_log_short_fine',lookback=144,patch=6),
      Config(name='season_log_q50',seasonal='smooth',quantile=.5)]
    return configs

def encode(raw,cfg,scale):
    return np.log1p(raw) if cfg.transform=='log' else np.arcsinh(raw/scale)

def seasonal(raw,origin):
    """289th step intentionally repeats first phase from strictly past rows."""
    result=[]
    for h in range(289):
        ix=np.arange(origin+h-288,-1,-288);ix=ix[ix<origin]
        assert len(ix)>0 and max(ix)<origin
        result.append(np.exp(np.log(raw[ix]).mean(0)))
    return np.array(result)

def smooth(a,width=13):
    p=np.pad(a,((0,0),(width//2,width//2),(0,0)),mode='edge')
    c=np.concatenate([np.zeros_like(p[:,:1]),p.cumsum(1)],axis=1)
    return (c[:,width:]-c[:,:-width])/width

class Bank:
    def __init__(self,data,cutoff,cfg,device,training=True):
        raw=data.values[:cutoff].copy();assert len(raw)==cutoff
        self.cfg=cfg;self.cutoff=cutoff;self.device=device
        scale=np.maximum(np.median(raw,axis=0),1.) if cfg.transform=='asinh' else np.ones(217)
        enc=encode(raw,cfg,scale);mu=enc.mean(0);sd=np.maximum(enc.std(0),.1)
        self.origins=list(range(max(288,cfg.lookback),cutoff,6)) if training else []
        self.origins.append(cutoff)
        bases=np.stack([seasonal(raw,o) for o in self.origins])
        baseenc=encode(bases,cfg,scale)
        if cfg.seasonal=='smooth':baseenc=smooth(baseenc)
        def tensor(a):return torch.tensor(a,device=device,dtype=torch.float32)
        self.z=tensor((enc-mu)/sd);self.raw=tensor(raw);self.enc=tensor(enc)
        self.scale=tensor(scale);self.mu=tensor(mu);self.sd=tensor(sd)
        self.base=tensor(baseenc).transpose(1,2)
        self.clock=tensor(data.clock[:cutoff+289]);z=(enc-mu)/sd
        self.globalstats=tensor(np.column_stack([z.mean(1),z.std(1)]))
        self.os=torch.tensor(self.origins,device=device);self.h=torch.arange(289,device=device)
        self.back=torch.arange(-cfg.lookback,0,device=device)
        self.hw=tensor(np.ones(289));self.scales=None
        if training:
            grid=np.array(self.origins[:-1])[:,None]+np.arange(289);mask=grid<cutoff
            y=raw[grid.clip(0,cutoff-1)][mask];p=bases[:-1][mask]
            self.scales=metrics(y,p)
            err=(encode(p,cfg,scale)-encode(y,cfg,scale))/sd
            self.scales['pinball']=float(np.maximum(-cfg.quantile*err,(1-cfg.quantile)*err).mean())
            self.hw=tensor(len(mask)/np.maximum(mask.sum(0),1))

    def batch(self,ids=None,predict=False):
        if predict:ids=torch.tensor([len(self.origins)-1],device=self.device)
        o=self.os[ids];hi=o[:,None]+self.back;future=o[:,None]+self.h
        b={'x':self.z[hi].transpose(1,2),'clock':self.clock[hi],'global':self.globalstats[hi],
           'future':self.clock[future],'base':self.base[ids], 'mu':self.mu,'sd':self.sd,'scale':self.scale}
        if not predict:
            mask=(future<self.cutoff)[:,None,:]
            b.update(y=self.raw[future.clamp_max(self.cutoff-1)].transpose(1,2),
               target=self.enc[future.clamp_max(self.cutoff-1)].transpose(1,2),weight=mask*self.hw,mask=mask)
        return b

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg.width
        self.embedding=nn.Embedding(217,16)
        self.projection=nn.Linear(cfg.patch*5,d)
        self.lstm=nn.LSTM(d,d,cfg.layers,batch_first=True,dropout=cfg.dropout if cfg.layers>1 else 0.)
        self.context=nn.Linear(18,d)
        self.state=nn.Linear(d*2,d)
        self.future=nn.Linear(6,d)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d,d*2),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d*2,12))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,b):
        x=b['x'];n,c,l=x.shape;cfg=self.cfg
        wm=x.mean(-1,keepdim=True);ws=x.std(-1,keepdim=True,unbiased=False).clamp_min(.1)
        z=(x-wm)/ws
        shared=torch.cat([b['clock'],b['global']],-1)[:,None].expand(-1,c,-1,-1)
        token=torch.cat([z[...,None],shared],-1).reshape(n*c,l//cfg.patch,cfg.patch*5)
        seq=self.lstm(self.projection(token))[0]
        hidden=self.state(torch.cat([seq[:,-1],seq.mean(1)],-1)).reshape(n,c,-1)
        hidden=hidden+self.context(torch.cat([self.embedding.weight[None].expand(n,-1,-1),wm,ws],-1))
        step=torch.arange(0,289,12,device=x.device)
        phase=b['future'][:,None,:, :].expand(-1,c,-1,-1)[:,:,step]
        pos=(step.float()/288)[None,None,:,None].expand(n,c,-1,1)
        base=(b['base']-b['mu'][None,:,None])/b['sd'][None,:,None]
        bn=((base-wm)/ws)[:,:,step,None]
        level=wm[:,:,None,:].expand(-1,-1,len(step),-1)
        spread=ws[:,:,None,:].expand(-1,-1,len(step),-1)
        future=torch.cat([phase,pos,bn,level,spread],-1)
        h=hidden[:,:,None,:]+self.future(future)
        out=self.head(self.norm(h)).flatten(2)[:,:,:289]
        center=b['base'] if cfg.seasonal!='none' else wm*b['sd'][None,:,None]+b['mu'][None,:,None]
        return center+out*ws*b['sd'][None,:,None]

def decode(pred,b,cfg):
    if cfg.transform=='log':return torch.expm1(pred.clamp(0,23))
    return torch.sinh(pred.clamp(0,14))*b['scale'][None,:,None]

def loss(pred,b,cfg,scales):
    weight=b['weight'];den=weight.sum()*217
    err=(pred-b['target'])/b['sd'][None,:,None]
    pin=torch.maximum(-cfg.quantile*err,(1-cfg.quantile)*err)
    primary=(pin*weight).sum()/den/max(scales['pinball'],1e-6)
    e=decode(pred,b,cfg)-b['y'];a=e.abs()
    def avg(v,w=weight):return (v*w).sum()/(w.sum()*217)
    terms=[avg(a)/scales['MAE'],torch.sqrt(avg(e*e)+1)/scales['RMSE'],avg(a/b['y'])*100/scales['MAPE']]
    for key,t in [('M3',3e5),('M6',1e6)]:
        w=weight*(b['y']>=t);terms.append((a/b['y']*w).sum()/w.sum().clamp_min(1)*100/scales[key])
    return primary+cfg.metric_weight*torch.stack(terms).mean()

def infer(model,bank):
    model.eval();b=bank.batch(predict=True)
    with torch.inference_mode():p=decode(model(b),b,model.cfg).squeeze(0).T
    return p.double().cpu().numpy()

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False

def source_hash():return hashlib.sha256((sha(__file__)+sha(ROOT/'protocol.json')).encode()).hexdigest()

class Ledger:
    def __enter__(self):
        self.path=ROOT/'runs/budget.json';self.state=read_json(self.path) if self.path.exists() else {'cap_seconds':5400,'charged_seconds':0,'events':[]}
        self.start=time.perf_counter();self.check();return self
    def check(self):
        if self.state['charged_seconds']+time.perf_counter()-self.start>=self.state['cap_seconds']:raise RuntimeError('Pure LSTM GPU budget reached')
    def __exit__(self,typ,val,tb):
        seconds=time.perf_counter()-self.start;self.state['charged_seconds']+=seconds
        self.state['events'].append({'seconds':seconds,'finished':typ is None,'utc_epoch':time.time()});write_json(self.path,self.state)

def train(cfg,origin,steps=(300,600,1200)):
    torch.set_num_threads(4);seed_all(cfg.seed)
    out=ROOT/f'runs/models/{cfg.name}/seed{cfg.seed}/{origin}';out.mkdir(parents=True,exist_ok=True)
    data=Data();identity={'config':dataclasses.asdict(cfg),'origin':origin,'steps':list(steps),'source':source_hash(),'data':data.fingerprint}
    if (out/'complete.json').exists():assert read_json(out/'complete.json')['identity']==identity;return
    with Ledger() as ledger:
        bank=Bank(data,origin,cfg,'cuda');model=Model(cfg).cuda();torch.cuda.reset_peak_memory_stats()
        opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
        history=[];losses=[]
        for step in range(1,max(steps)+1):
            ledger.check();model.train();ids=torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda');b=bank.batch(ids)
            opt.zero_grad(set_to_none=True);value=loss(model(b),b,cfg,bank.scales);assert torch.isfinite(value)
            value.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();losses.append(float(value.detach()))
            if step in steps:
                p=infer(model,bank);np.save(out/f'prediction{step:04}.npy',p)
                torch.save({'config':dataclasses.asdict(cfg),'state_dict':model.state_dict(),'identity':identity,'step':step},out/f'step{step:04}.pt')
                row={'step':step,'loss':float(np.mean(losses[-100:])),'seconds':time.perf_counter()-ledger.start};history.append(row)
                print('TRAIN',cfg.name,origin,cfg.seed,row,flush=True)
        write_json(out/'complete.json',{'identity':identity,'history':history,'parameters':sum(p.numel() for p in model.parameters()),'peak_cuda_bytes':torch.cuda.max_memory_allocated()})
    del model,bank;gc.collect();torch.cuda.empty_cache()

def load(path,origin,device='cuda'):
    ck=torch.load(path,map_location=device,weights_only=True);cfg=Config(**ck['config'])
    assert ck['identity']['source']==source_hash() and ck['identity']['origin']==origin
    data=Data();assert ck['identity']['data']==data.fingerprint
    model=Model(cfg).to(device);model.load_state_dict(ck['state_dict']);bank=Bank(data,origin,cfg,device,training=False)
    return model,bank

def verify():
    torch.set_num_threads(4);seed_all(42);data=Data();cfg=configurations()[4]
    bank=Bank(data,576,cfg,'cuda');other=Data();other.values[576:]*=99;changed=Bank(other,576,cfg,'cuda')
    assert torch.equal(bank.z,changed.z) and torch.equal(bank.base,changed.base)
    assert np.array_equal(seasonal(data.values,576)[0],seasonal(data.values,576)[288])
    model=Model(cfg).cuda();b=bank.batch(torch.tensor([0],device='cuda'));opt=torch.optim.AdamW(model.parameters(),lr=.002)
    model.eval();first=float(loss(model(b),b,cfg,bank.scales).detach());model.train()
    for _ in range(120):
        opt.zero_grad();v=loss(model(b),b,cfg,bank.scales);v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    model.eval();last=float(loss(model(b),b,cfg,bank.scales).detach());assert last<first*.8,(first,last)
    p=infer(model,bank);np.testing.assert_array_equal(p,infer(model,changed))
    path=ROOT/'runs/verification.pt';path.parent.mkdir(exist_ok=True);torch.save(model.state_dict(),path)
    restored=Model(cfg).cuda();restored.load_state_dict(torch.load(path,weights_only=True));np.testing.assert_array_equal(p,infer(restored,bank))
    write_json(ROOT/'runs/verification.json',{'prefix_invariance':True,'step289':True,'reload_exact':True,'fixed_batch_initial_loss':first,'fixed_batch_final_loss':last,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name()})
    print('VERIFIED',first,last,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['verify','screen','train']);p.add_argument('--config',type=int,default=0)
    p.add_argument('--origins',type=int,nargs='+',default=[720,864,1008]);p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,nargs='+',default=[300,600,1200]);a=p.parse_args()
    if a.mode=='verify':
        with Ledger():verify()
    else:
        for cfg in configurations() if a.mode=='screen' else [configurations()[a.config]]:
            cfg.seed=a.seed
            for origin in a.origins:train(cfg,origin,a.steps)
