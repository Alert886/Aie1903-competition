import dataclasses,math,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import scratch_core as acc
from scratch_core import Bank as OriginalBank, Bank as PreviousBank, Config as PreviousConfig
from common import CELLS,THRESHOLDS,KEYS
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
        self.embedding=nn.Embedding(CELLS,16)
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
        else:mix=.15+.7*torch.sigmoid((b['anchor']-math.log(THRESHOLDS[1]))/.5)
        pred=(1-mix)*log_pred+mix*raw_pred
        return {'prediction':pred,'location':location,'raw_prediction':raw_pred,'shape_residual':shape,'mix':mix}
