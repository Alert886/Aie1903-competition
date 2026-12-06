"""Low-capacity, from-scratch LSTM refinement. Training reads raw competition CSVs only."""
import argparse, dataclasses, gc, hashlib, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'lstm_pure_next'
sys.path.insert(0,str(PREVIOUS))
from pure_lstm import Bank,Data,decode,metrics,seasonal,sha,write_json,read_json

@dataclasses.dataclass
class Config:
    name:str='segment64_q45'
    lookback:int=288
    width:int=64
    layers:int=1
    patch:int=12
    transform:str='log'
    seasonal:str='smooth'
    quantile:float=.45
    metric_weight:float=4.
    absolute_weight:float=1.
    lr:float=3e-4
    windows:int=4
    seed:int=42
    dropout:float=.1
    decoder:str='segment'
    prior:float=0.
    bound:float=0.
    trend:bool=False

def configurations():
    return [Config(),Config(name='segment64_q50',quantile=.5),Config(name='segment32_q45',width=32),
      Config(name='smooth64_q45',decoder='smooth'),Config(name='smooth64_q50',decoder='smooth',quantile=.5),
      Config(name='smooth64_absolute',decoder='smooth',absolute_weight=2.),
      Config(name='smooth64_shrink',decoder='smooth',prior=.5,bound=1.),
      Config(name='smooth64_season',decoder='smooth',prior=1.,bound=.5),
      Config(name='smooth32_shrink',decoder='smooth',prior=.5,bound=1.,width=32),
      Config(name='smooth64_trend',decoder='smooth',prior=.5,bound=1.,trend=True)]

def runtime(seed=42):
    torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg.width
        self.embedding=nn.Embedding(217,12)
        self.projection=nn.Linear(cfg.patch*5,d)
        self.lstm=nn.LSTM(d,d,batch_first=True)
        self.context=nn.Linear(16,d)
        self.state=nn.Linear(d*2,d)
        self.future=nn.Linear(7,d)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d,12 if cfg.decoder=='segment' else 1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,b):
        x=b['x'];n,c,l=x.shape;cfg=self.cfg
        wm=x.mean(-1,keepdim=True);ws=x.std(-1,keepdim=True,unbiased=False).clamp_min(.1)
        z=(x-wm)/ws
        shared=torch.cat([b['clock'],b['global']],-1)[:,None].expand(-1,c,-1,-1)
        token=torch.cat([z[...,None],shared],-1).reshape(n*c,l//cfg.patch,cfg.patch*5)
        seq=self.lstm(self.projection(token))[0]
        hidden=self.state(torch.cat([seq[:,-1],seq.mean(1)],-1)).reshape(n,c,-1)
        trend12=x[:,:,-12:].mean(-1,keepdim=True)-wm
        trend72=x[:,:,-72:].mean(-1,keepdim=True)-wm
        if not cfg.trend:trend12=torch.zeros_like(wm);trend72=torch.zeros_like(wm)
        hidden=hidden+self.context(torch.cat([self.embedding.weight[None].expand(n,-1,-1),wm,ws,trend12,trend72],-1))
        step=torch.arange(0,289,12,device=x.device) if cfg.decoder=='segment' else torch.arange(0,289,4,device=x.device)
        phase=b['future'][:,None].expand(-1,c,-1,-1)[:,:,step]
        sin=phase[...,0:1];cos=phase[...,1:2];harmonics=torch.cat([phase,2*sin*cos,cos.square()-sin.square()],-1)
        pos=(step.float()/288)[None,None,:,None].expand(n,c,-1,1)
        base=(b['base']-b['mu'][None,:,None])/b['sd'][None,:,None]
        bn=((base-wm)/ws)[:,:,step,None]
        pastlevel=wm[:,:,None,:].expand(-1,-1,len(step),-1)
        h=hidden[:,:,None,:]+self.future(torch.cat([harmonics,pos,bn,pastlevel],-1))
        out=self.head(self.norm(h))
        if cfg.decoder=='segment':out=out.flatten(2)[:,:,:289]
        else:out=F.interpolate(out.squeeze(-1),size=289,mode='linear',align_corners=True)
        residual=out*ws*b['sd'][None,:,None]
        if cfg.bound:residual=cfg.bound*torch.tanh(residual/cfg.bound)
        window_center=wm*b['sd'][None,:,None]+b['mu'][None,:,None]
        center=cfg.prior*b['base']+(1-cfg.prior)*window_center
        return center+residual

def loss(pred,b,cfg,scales):
    weight=b['weight'];den=weight.sum()*217
    err=(pred-b['target'])/b['sd'][None,:,None]
    pin=torch.maximum(-cfg.quantile*err,(1-cfg.quantile)*err)
    primary=(pin*weight).sum()/den/max(scales['pinball'],1e-6)
    e=decode(pred,b,cfg)-b['y'];a=e.abs()
    def avg(v,w=weight):return (v*w).sum()/(w.sum()*217)
    terms=[cfg.absolute_weight*avg(a)/scales['MAE'],cfg.absolute_weight*torch.sqrt(avg(e*e)+1)/scales['RMSE'],avg(a/b['y'])*100/scales['MAPE']]
    for key,t in [('M3',3e5),('M6',1e6)]:
        w=weight*(b['y']>=t);terms.append((a/b['y']*w).sum()/w.sum().clamp_min(1)*100/scales[key])
    return primary+cfg.metric_weight*torch.stack(terms).sum()/(2*cfg.absolute_weight+3)

def infer(model,bank):
    model.eval();b=bank.batch(predict=True)
    with torch.inference_mode():p=decode(model(b),b,model.cfg).squeeze(0).T
    return p.double().cpu().numpy()

def source_hash():
    paths=[Path(__file__),ROOT/'protocol.json',PREVIOUS/'pure_lstm.py',ROOT.parent/'lstm_scratch/lstm_lab/core.py']
    return hashlib.sha256(''.join(sha(p) for p in paths).encode()).hexdigest()

class Ledger:
    def __enter__(self):
        self.path=ROOT/'runs/budget.json';self.state=read_json(self.path) if self.path.exists() else {'cap_seconds':3600,'charged_seconds':0.,'events':[]}
        self.start=time.perf_counter();self.check();return self
    def check(self):
        if self.state['charged_seconds']+time.perf_counter()-self.start>=self.state['cap_seconds']:raise RuntimeError('Refinement GPU budget reached')
    def __exit__(self,typ,val,tb):
        seconds=time.perf_counter()-self.start;self.state['charged_seconds']+=seconds
        self.state['events'].append({'seconds':seconds,'finished':typ is None,'utc_epoch':time.time()});write_json(self.path,self.state)

def train(cfg,origin,steps=(75,150,300,600)):
    runtime(cfg.seed);data=Data()
    out=ROOT/f'runs/models/{cfg.name}/seed{cfg.seed}/{origin}';out.mkdir(parents=True,exist_ok=True)
    identity={'config':dataclasses.asdict(cfg),'origin':origin,'steps':list(steps),'source':source_hash(),'data':data.fingerprint}
    if (out/'complete.json').exists():assert read_json(out/'complete.json')['identity']==identity;return
    with Ledger() as ledger:
        bank=Bank(data,origin,cfg,'cuda');model=Model(cfg).cuda();torch.cuda.reset_peak_memory_stats()
        opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01);history=[];values=[]
        for step in range(1,max(steps)+1):
            ledger.check();model.train();b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
            opt.zero_grad(set_to_none=True);v=loss(model(b),b,cfg,bank.scales);assert torch.isfinite(v)
            v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();values.append(float(v.detach()))
            if step in steps:
                pred=infer(model,bank);np.save(out/f'prediction{step:04}.npy',pred)
                torch.save({'config':dataclasses.asdict(cfg),'state_dict':model.state_dict(),'identity':identity,'step':step},out/f'step{step:04}.pt')
                row={'step':step,'loss':float(np.mean(values[-75:])),'seconds':time.perf_counter()-ledger.start};history.append(row)
                print('TRAIN',cfg.name,origin,cfg.seed,row,flush=True)
        write_json(out/'complete.json',{'identity':identity,'history':history,'parameters':sum(p.numel() for p in model.parameters()),'peak_cuda_bytes':torch.cuda.max_memory_allocated()})
    del bank,model;gc.collect();torch.cuda.empty_cache()

def load(path,origin,device='cuda'):
    runtime();ck=torch.load(path,map_location=device,weights_only=True);cfg=Config(**ck['config'])
    assert ck['identity']['source']==source_hash() and ck['identity']['origin']==origin
    data=Data();assert ck['identity']['data']==data.fingerprint
    model=Model(cfg).to(device);model.load_state_dict(ck['state_dict']);return model,Bank(data,origin,cfg,device,training=False)

def verify(device):
    runtime();data=Data();cfg=configurations()[6];bank=Bank(data,576,cfg,device)
    changed=Data();changed.values[576:]*=97;other=Bank(changed,576,cfg,device)
    assert torch.equal(bank.z,other.z) and torch.equal(bank.base,other.base)
    assert np.array_equal(seasonal(data.values,576)[0],seasonal(data.values,576)[288])
    model=Model(cfg).to(device);b=bank.batch(torch.tensor([0],device=device));opt=torch.optim.AdamW(model.parameters(),lr=.002)
    model.eval();first=float(loss(model(b),b,cfg,bank.scales).detach());model.train()
    for _ in range(160):
        opt.zero_grad();v=loss(model(b),b,cfg,bank.scales);v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    model.eval();last=float(loss(model(b),b,cfg,bank.scales).detach());assert last<first*.85,(first,last)
    p=infer(model,bank);np.testing.assert_array_equal(p,infer(model,other))
    path=ROOT/f'runs/verify_{device}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),path)
    restored=Model(cfg).to(device);restored.load_state_dict(torch.load(path,map_location=device,weights_only=True));np.testing.assert_array_equal(p,infer(restored,bank))
    write_json(ROOT/f'runs/verification_{device}.json',{'prefix_invariance':True,'step289':True,'reload_exact':True,'initial_loss':first,'final_loss':last,
       'torch':torch.__version__,'cuda':torch.version.cuda,'device':device,'cudnn_deterministic':torch.backends.cudnn.deterministic,'tf32':torch.backends.cudnn.allow_tf32})
    print('VERIFIED',device,first,last,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['verify','screen','train']);p.add_argument('--device',default='cuda');p.add_argument('--config',type=int,default=0)
    p.add_argument('--origins',type=int,nargs='+',default=[720,864,1008]);p.add_argument('--steps',type=int,nargs='+',default=[75,150,300,600]);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.mode=='verify':
        if a.device=='cuda':
            with Ledger():verify(a.device)
        else:verify(a.device)
    else:
        for cfg in configurations() if a.mode=='screen' else [configurations()[a.config]]:
            cfg.seed=a.seed
            for origin in a.origins:train(cfg,origin,a.steps)
