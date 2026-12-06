"""Adapted from lstm_pure_next and lstm_accuracy_next. Random weights; raw Cell 30 data only."""
import dataclasses,random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import metrics, THRESHOLDS, KEYS

def encode(raw,cfg,scale):
    return np.log1p(raw) if cfg.transform=='log' else np.arcsinh(raw/scale)

def seasonal(raw,origin):
    """289th step intentionally repeats first phase from strictly past rows."""
    result=[]
    for h in range(289):
        ix=np.arange(origin+h-288,-1,-288);ix=ix[ix<origin]
        assert len(ix)>0 and max(ix)<origin
        result.append(np.expm1(np.log1p(raw[ix]).mean(0)))
    return np.array(result)

def smooth(a,width=13):
    p=np.pad(a,((0,0),(width//2,width//2),(0,0)),mode='edge')
    c=np.concatenate([np.zeros_like(p[:,:1]),p.cumsum(1)],axis=1)
    return (c[:,width:]-c[:,:-width])/width

class Bank:
    def __init__(self,data,cutoff,cfg,device,training=True):
        raw=data.values[:cutoff].copy();assert len(raw)==cutoff
        self.cfg=cfg;self.cutoff=cutoff;self.device=device
        scale=np.maximum(np.median(raw,axis=0),1.) if cfg.transform=='asinh' else np.ones(raw.shape[1])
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

@dataclasses.dataclass
class Config:
    cells:int=30
    name:str='point_none_direct'
    lookback:int=288
    width:int=128
    patch:int=12
    transform:str='log'
    seasonal:str='smooth'
    quantile:float=.45
    head:str='point'
    peers:bool=False
    prior:float=0.
    augment:float=0.
    multiscale:bool=True
    short_anchor:float=0.
    metric_weight:float=3.
    lr:float=1e-4
    windows:int=4
    seed:int=42
    dropout:float=.1

def runtime(seed=42):
    torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg.width
        self.embedding=nn.Embedding(cfg.cells,16);self.context=nn.Linear(18,d)
        self.projection=nn.Linear(cfg.patch*9,d);self.lstm=nn.LSTM(d,d,batch_first=True)
        self.encnorm=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,d*2),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d*2,d))
        self.future=nn.Linear(7,d);self.attention=nn.MultiheadAttention(d,4,dropout=cfg.dropout,batch_first=True)
        self.norm=nn.LayerNorm(d);outputs={'point':1,'mq':5,'normal':2}[cfg.head]
        self.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d,outputs))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        if cfg.head=='mq':self.head[-1].bias.data[1:].fill_(-2.)
        if cfg.head=='normal':self.head[-1].bias.data[1:].fill_(-.5)

    def forward(self,b):
        cfg=self.cfg;x=b['x'];n,c,l=x.shape;d=cfg.width
        wm=x.mean(-1,keepdim=True);ws=x.std(-1,keepdim=True,unbiased=False).clamp_min(.1);z=(x-wm)/ws
        basez=(b['base']-b['mu'][None,:,None])/b['sd'][None,:,None]
        if cfg.peers:
            # Correlations use this input window only; no future other-cell values.
            correlation=z @ z.transpose(1,2)/l
            correlation=correlation.masked_fill(torch.eye(c,device=x.device,dtype=torch.bool)[None],-1e4)
            vals,ix=correlation.topk(min(8,c-1),dim=-1);adj=torch.zeros_like(correlation).scatter(-1,ix,(5*vals).softmax(-1))
            peer=adj @ z;peerbase=adj @ basez
        else:peer=torch.zeros_like(z);peerbase=torch.zeros_like(basez)
        hist=z
        if self.training and cfg.augment:
            mask=(torch.rand(n,c,l//cfg.patch,1,device=x.device)<cfg.augment).expand(-1,-1,-1,cfg.patch).reshape(n,c,l)
            hist=hist.masked_fill(mask,0.)+.03*torch.randn_like(hist)
        pooled=[]
        for k in [13,73]:pooled.append(F.avg_pool1d(F.pad(hist.reshape(n*c,1,l),(k//2,k//2),mode='replicate'),k,stride=1).reshape(n,c,l))
        shared=torch.cat([b['clock'],b['global']],-1)[:,None].expand(-1,c,-1,-1)
        features=torch.cat([hist[...,None],shared,pooled[0][...,None],pooled[1][...,None],peer[...,None],(hist-peer)[...,None]],-1)
        tokens=self.projection(features.reshape(n*c,l//cfg.patch,cfg.patch*9));sequences=[]
        for scale in [1,3,6] if cfg.multiscale else [1]:
            t=tokens if scale==1 else F.avg_pool1d(tokens.transpose(1,2),scale).transpose(1,2)
            h=self.encnorm(t+self.lstm(t)[0]);sequences.append(h+self.ff(h))
        memory=torch.cat(sequences,1)
        context=self.context(torch.cat([self.embedding.weight[None].expand(n,-1,-1),wm,ws],-1)).reshape(n*c,1,d)
        step=torch.arange(0,289,4,device=x.device)
        phase=b['future'][:,None].expand(-1,c,-1,-1)[:,:,step]
        pos=(step.float()/288)[None,None,:,None].expand(n,c,-1,1)
        ownbase=((basez-wm)/ws)[:,:,step,None]
        otherbase=peerbase[:,:,step,None]
        level=wm[:,:,None,:].expand(-1,-1,len(step),-1);spread=ws[:,:,None,:].expand(-1,-1,len(step),-1)
        query=self.future(torch.cat([phase,pos,ownbase,otherbase,level,spread],-1)).reshape(n*c,len(step),d)+context
        decoded=self.attention(query,memory,memory,need_weights=False)[0]
        raw=self.head(self.norm(query+decoded)).transpose(1,2)
        raw=F.interpolate(raw,size=289,mode='linear',align_corners=True).transpose(1,2).reshape(n,c,289,-1)
        factor=ws*b['sd'][None,:,None]
        center=cfg.prior*b['base']+(1-cfg.prior)*(wm*b['sd'][None,:,None]+b['mu'][None,:,None])
        loc=center+raw[...,0]*factor
        if cfg.short_anchor:
            recent=b['mu'][None,:,None]+b['sd'][None,:,None]*x[...,-12:].mean(-1,keepdim=True)
            corresponding=b['base'][...,276:288].mean(-1,keepdim=True)
            adjustment=(recent-corresponding).clamp(-.7,.7)
            loc=loc+cfg.short_anchor*adjustment*torch.exp(-torch.arange(289,device=x.device)/72.)
        if cfg.head=='point':return {'point':loc}
        if cfg.head=='mq':
            intervals=F.softplus(raw[...,1:])*factor[...,None]
            q40=loc-intervals[...,0];q20=q40-intervals[...,1]
            q60=loc+intervals[...,2];q80=q60+intervals[...,3]
            quantiles=torch.stack([q20,q40,loc,q60,q80],-1)
            # Smooth predicted-level rule: lower quantiles at low flow, higher at peaks.
            mix=.25+.5*torch.sigmoid((loc-np.log(THRESHOLDS[0]))/.8)
            return {'point':(1-mix)*q40+mix*q60,'quantiles':quantiles}
        sigma=(.1+F.softplus(raw[...,1])).clamp_max(2.)*factor
        sigma=sigma.clamp(.03,1.5)
        beta=-.5+.75*torch.sigmoid((loc-np.log(THRESHOLDS[0]))/.8)
        return {'point':loc+beta*sigma.square(),'location':loc,'sigma':sigma}

def loss(out,b,cfg,scales):
    w=b['weight'];den=w.sum()*b['x'].shape[1];sd=b['sd'][None,:,None]
    if cfg.head=='mq':
        error=(out['quantiles']-b['target'][...,None])/sd[...,None]
        q=torch.tensor([.2,.4,.5,.6,.8],device=error.device)
        primary=(torch.maximum(-q*error,(1-q)*error)*w[...,None]).sum()/den/5/max(scales['pinball'],1e-6)
    elif cfg.head=='normal':
        z=(b['target']-out['location'])/out['sigma']
        primary=((.5*z.square()+torch.log(out['sigma']/sd))*w).sum()/den
    else:
        error=(out['point']-b['target'])/sd
        primary=(torch.maximum(-cfg.quantile*error,(1-cfg.quantile)*error)*w).sum()/den/max(scales['pinball'],1e-6)
    pred=torch.expm1(out['point'].clamp(0,23));e=pred-b['y'];a=e.abs()
    def avg(v):return (v*w).sum()/den
    terms=[avg(a)/scales['MAE'],torch.sqrt(avg(e.square())+1)/scales['RMSE'],((a/b['y'].clamp_min(1))*w*(b['y']>0)).sum()/(w*(b['y']>0)).sum().clamp_min(1)*100/max(scales['MAPE'],1e-6)]
    for key,t in [(KEYS[3],THRESHOLDS[0]),(KEYS[4],THRESHOLDS[1])]:
        sub=w*(b['y']>=t);terms.append((a/b['y'].clamp_min(1)*sub).sum()/sub.sum().clamp_min(1)*100/max(scales[key],1e-6))
    return primary+cfg.metric_weight*torch.stack(terms).mean()

def infer(model,bank):
    model.eval()
    with torch.inference_mode():pred=torch.expm1(model(bank.batch(predict=True))['point'].clamp(0,23)).squeeze(0).T
    return pred.double().cpu().numpy()
