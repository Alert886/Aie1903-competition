"""Random-initialized dual LSTM with causal daily level/shape separation."""
import argparse,dataclasses,gc,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'lstm_pure_next'))
from pure_lstm import Bank as OriginalBank,Data,metrics,sha,read_json,write_json

@dataclasses.dataclass
class Config:
    name:str='daily_log_s1'
    anchor:str='daily'
    expert:str='log'
    smoothing:int=1
    lookback:int=288
    width:int=64
    transform:str='log'
    seasonal:str='raw'
    quantile:float=.45
    windows:int=4
    lr:float=3e-4
    dropout:float=.1
    seed:int=42

def configurations():
    return [Config(name=f'{a}_{e}_s{s}',anchor=a,expert=e,smoothing=s) for a in ['daily','recent','shrunk'] for e in ['log','mean','gate'] for s in [1,13]]

def runtime(seed=42):
    import random
    torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False

def components(raw,origin,cfg):
    # Each block ends before origin. Phase h=288 uses phase0, never a future row.
    days=np.stack([np.log1p(raw[origin-k*288:origin-(k-1)*288]) for k in range(1,min(origin//288,5)+1)])
    levels=days.mean(1,keepdims=True);weights=.5**np.arange(len(days));weights/=weights.sum()
    shape=((days-levels)*weights[:,None,None]).sum(0)
    if cfg.smoothing>1:
        # Circular smoothing joins two past-visible ends of the same day profile.
        shape=sum(np.roll(shape,k,axis=0) for k in range(-cfg.smoothing//2+1,cfg.smoothing//2+1))/cfg.smoothing
    shape-=shape.mean(0)
    deseason=days[0]-shape
    daily=levels[0,0];recent=deseason[-24:].mean(0);previous=deseason[-48:-24].mean(0)
    level={'daily':daily,'recent':recent,'shrunk':.5*(daily+recent)}[cfg.anchor]
    future=shape[np.arange(289)%288]+level
    return shape,deseason,level,future,np.stack([recent-daily,recent-previous],-1)

class Bank(OriginalBank):
    def __init__(self,data,cutoff,cfg,device,training=True):
        super().__init__(data,cutoff,cfg,device,training)
        raw=data.values[:cutoff].copy();rows=[components(raw,o,cfg) for o in self.origins]
        def t(a):return torch.tensor(np.array(a),device=device,dtype=torch.float32)
        self.profile=t([r[0] for r in rows]).transpose(1,2)
        self.deseason=t([r[1] for r in rows]).transpose(1,2)
        self.level=t([r[2] for r in rows])
        self.anchor=t([r[3] for r in rows]).transpose(1,2)
        self.level_features=t([r[4] for r in rows])
        self.rawscale=t(np.maximum(raw.mean(0),1.))
        if training:
            grid=np.array(self.origins[:-1])[:,None]+np.arange(289);mask=grid<cutoff
            y=raw[grid.clip(0,cutoff-1)][mask];p=np.expm1(np.array([r[3] for r in rows[:-1]]))[mask]
            self.scales['raw_normalized_mse']=float(np.mean(((p-y)/self.rawscale.cpu().numpy())**2))

    def batch(self,ids=None,predict=False):
        if predict:ids=torch.tensor([len(self.origins)-1],device=self.device)
        b=super().batch(ids,predict)
        b.update(profile=self.profile[ids],deseason=self.deseason[ids],level=self.level[ids],anchor=self.anchor[ids],
            level_features=self.level_features[ids],rawscale=self.rawscale)
        return b

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg.width
        self.embedding=nn.Embedding(217,16)
        self.slow_projection=nn.Linear(8,d);self.fast_projection=nn.Linear(8*6,d)
        self.slow_lstm=nn.LSTM(d,d,batch_first=True);self.fast_lstm=nn.LSTM(d,d,batch_first=True)
        self.slow_norm=nn.LayerNorm(d);self.fast_norm=nn.LayerNorm(d)
        self.query=nn.Linear(7+16,d)
        self.slow_head=nn.Sequential(nn.Linear(d*2,d),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d,1))
        self.fast_head=nn.Sequential(nn.Linear(d*2,d),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d,2))
        for head in [self.slow_head,self.fast_head]:nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)

    def forward(self,b):
        x=b['x'];n,c,l=x.shape;d=self.cfg.width;sd=b['sd'][None,:,None]
        residual=(b['deseason']-b['level'][...,None])/sd
        diff=F.pad(residual[...,1:]-residual[...,:-1],(1,0))
        shared=torch.cat([b['clock'],b['global']],-1)[:,None].expand(-1,c,-1,-1)
        f=torch.cat([x[...,None],residual[...,None],diff[...,None],(b['profile']/sd)[...,None],shared],-1)
        slow=F.avg_pool1d(f.reshape(n*c,l,8).transpose(1,2),12).transpose(1,2)
        fast=f.reshape(n*c,l//6,6*8)
        hs=self.slow_norm(self.slow_lstm(self.slow_projection(slow))[0]);hf=self.fast_norm(self.fast_lstm(self.fast_projection(fast))[0])
        slow_state=(hs[:,-1]+hs.mean(1))*.5;fast_state=(hf[:,-1]+hf.mean(1))*.5
        def decode(step,state,head):
            phase=b['future'][:,None].expand(-1,c,-1,-1)[:,:,step]
            pos=(step.float()/288)[None,None,:,None].expand(n,c,-1,1)
            profile=(b['profile']/sd)[:,:,step%288,None]
            anchor=((b['anchor']-b['mu'][None,:,None])/sd)[:,:,step,None]
            shifts=(b['level_features']/sd).unsqueeze(2).expand(-1,-1,len(step),-1)
            emb=self.embedding.weight[None,:,None].expand(n,-1,len(step),-1)
            query=self.query(torch.cat([phase,pos,profile,anchor,shifts,emb],-1)).reshape(n*c,len(step),d)
            values=head(torch.cat([query,state[:,None].expand(-1,len(step),-1)],-1)).transpose(1,2)
            return F.interpolate(values,size=289,mode='linear',align_corners=True).transpose(1,2).reshape(n,c,289,-1)
        slow=decode(torch.arange(0,289,12,device=x.device),slow_state,self.slow_head)[...,0]*sd
        fast=decode(torch.arange(0,289,4,device=x.device),fast_state,self.fast_head)
        shape=fast[...,0];shape=(shape-shape.mean(-1,keepdim=True))*sd
        location=b['anchor']+slow+shape
        log_pred=torch.expm1(location.clamp(0,23))
        # Raw expert predicts a positive multiplier in raw traffic units.
        raw_pred=torch.expm1((b['anchor']+slow).clamp(0,23))*F.softplus(fast[...,1]+math.log(math.expm1(1.)))
        if self.cfg.expert=='log':mix=torch.zeros_like(log_pred)
        elif self.cfg.expert=='mean':mix=torch.full_like(log_pred,.5)
        else:mix=.15+.7*torch.sigmoid((b['anchor']-math.log(1e6))/.5)
        pred=(1-mix)*log_pred+mix*raw_pred
        return {'prediction':pred,'location':location,'raw_prediction':raw_pred,'shape_residual':shape,'mix':mix}

def loss(out,b,cfg,scales):
    w=b['weight'];den=w.sum()*217;e=out['prediction']-b['y'];a=e.abs();sd=b['sd'][None,:,None]
    avg=lambda v:(v*w).sum()/den
    le=(out['location']-b['target'])/sd
    primary=avg(torch.maximum(-cfg.quantile*le,(1-cfg.quantile)*le))/max(scales['pinball'],1e-6)
    if cfg.expert!='log':primary=primary+.25*avg(((out['raw_prediction']-b['y'])/b['rawscale'][None,:,None])**2)/max(scales['raw_normalized_mse'],1e-6)
    terms=[avg(a)/scales['MAE'],torch.sqrt(avg(e.square())+1)/scales['RMSE'],100*avg(a/b['y'])/scales['MAPE']]
    for key,t in [('M3',3e5),('M6',1e6)]:
        weight=w*(b['y']>=t);terms.append(100*(a/b['y']*weight).sum()/weight.sum().clamp_min(1)/scales[key])
    return primary+3*torch.stack(terms).mean()

def infer(model,bank):
    model.eval()
    with torch.inference_mode():p=model(bank.batch(predict=True))['prediction'].squeeze(0).T
    return p.double().cpu().numpy()

def source_hash():
    return hashlib.sha256(''.join(sha(p) for p in [Path(__file__),ROOT/'protocol.json',ROOT.parent/'lstm_pure_next/pure_lstm.py',ROOT.parent/'lstm_scratch/lstm_lab/core.py']).encode()).hexdigest()

class Ledger:
    def __enter__(self):
        self.p=ROOT/'runs/budget.json';self.state=read_json(self.p) if self.p.exists() else {'cap_seconds':7200,'charged_seconds':0.,'events':[]};self.start=time.perf_counter();return self
    def check(self):
        if self.state['charged_seconds']+time.perf_counter()-self.start>=7200:raise RuntimeError('Stage cap reached')
    def __exit__(self,typ,v,tb):
        seconds=time.perf_counter()-self.start;self.state['charged_seconds']+=seconds;self.state['events'].append({'seconds':seconds,'complete':typ is None,'epoch':time.time()});write_json(self.p,self.state)

def train(cfg,origin,steps=(100,250,500,1000)):
    runtime(cfg.seed);data=Data();folder=ROOT/f'runs/models/{cfg.name}/seed{cfg.seed}/{origin}';folder.mkdir(parents=True,exist_ok=True)
    identity={'config':dataclasses.asdict(cfg),'origin':origin,'steps':list(steps),'source':source_hash(),'data':data.fingerprint}
    if (folder/'complete.json').exists():assert read_json(folder/'complete.json')['identity']==identity;return
    with Ledger() as ledger:
        bank=Bank(data,origin,cfg,'cuda');model=Model(cfg).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01);history=[];values=[]
        torch.cuda.reset_peak_memory_stats()
        for step in range(1,max(steps)+1):
            ledger.check();model.train();b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
            opt.zero_grad(set_to_none=True);v=loss(model(b),b,cfg,bank.scales);assert torch.isfinite(v);v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();values.append(float(v.detach()))
            if step in steps:
                np.save(folder/f'prediction{step:04}.npy',infer(model,bank));torch.save({'config':dataclasses.asdict(cfg),'state_dict':model.state_dict(),'identity':identity,'step':step},folder/f'step{step:04}.pt')
                row={'step':step,'loss':float(np.mean(values[-100:])),'seconds':time.perf_counter()-ledger.start};history.append(row);print(cfg.name,origin,cfg.seed,row,flush=True)
        write_json(folder/'complete.json',{'identity':identity,'history':history,'parameters':sum(p.numel() for p in model.parameters()),'peak_cuda_bytes':torch.cuda.max_memory_allocated()})
    del bank,model;gc.collect();torch.cuda.empty_cache()

def load(path,origin,device='cuda'):
    runtime();ck=torch.load(path,map_location=device,weights_only=True);cfg=Config(**ck['config']);data=Data()
    assert ck['identity']['source']==source_hash() and ck['identity']['origin']==origin and ck['identity']['data']==data.fingerprint
    model=Model(cfg).to(device);model.load_state_dict(ck['state_dict']);return model,Bank(data,origin,cfg,device,False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['screen','train']);p.add_argument('--config',type=int,default=0);p.add_argument('--origins',nargs='+',type=int,default=[720,864,1008]);p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,nargs='+',default=[100,250,500,1000]);a=p.parse_args()
    for cfg in configurations() if a.mode=='screen' else [configurations()[a.config]]:
        cfg.seed=a.seed
        for o in a.origins:train(cfg,o,a.steps)
