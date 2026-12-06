import dataclasses,math,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import scratch_core as acc
from scratch_core import Bank as OriginalBank, Bank as PreviousBank, Config as PreviousConfig
from common import CELLS,THRESHOLDS,KEYS
@dataclasses.dataclass
class Config(PreviousConfig):
    name:str='point_supervised'
    head:str='point'
    peers:bool=True
    mask_ratio:float=.4
    pretrain_steps:int=0
    supervised_mask:bool=False

class Bank(PreviousBank):
    def batch(self,ids=None,predict=False):
        b=super().batch(ids,predict)
        if predict:ids=torch.tensor([len(self.origins)-1],device=self.device)
        hi=self.os[ids,None]+self.back
        # Raw log history bypasses fold statistics, so masked labels cannot leak
        # into encoder inputs via precomputed full-prefix normalization/global stats.
        b['history']=self.enc[hi].transpose(1,2)
        return b

def mask_patches(shape,patch,ratio,device):
    n,c,l=shape;count=max(1,min(l//patch-1,round(l//patch*ratio)))
    order=torch.rand(n,l//patch,device=device).argsort(-1)
    m=torch.zeros(n,l//patch,device=device,dtype=torch.bool).scatter(1,order[:,:count],True)
    # The exact same hidden time patches apply to ALL 217 cells in each window.
    return m[:,:,None].expand(-1,-1,patch).reshape(n,1,l).expand(-1,c,-1)

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg.width
        self.embedding=nn.Embedding(CELLS,16);self.context=nn.Linear(18,d)
        self.projection=nn.Linear(cfg.patch*10,d);self.lstm=nn.LSTM(d,d,batch_first=True)
        self.encnorm=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,d*2),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d*2,d))
        self.future=nn.Linear(7,d);self.attention=nn.MultiheadAttention(d,4,dropout=cfg.dropout,batch_first=True)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d,1 if cfg.head=='point' else 2))
        self.reconstruction_head=nn.Linear(d,cfg.patch)
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        if cfg.head=='normal':self.head[-1].bias.data[1:].fill_(-.5)

    def prepare(self,b,mask=None):
        x=b['history'];n,c,l=x.shape
        if mask is None:mask=torch.zeros_like(x,dtype=torch.bool)
        visible=(~mask).to(x.dtype);count=visible.sum(-1,keepdim=True).clamp_min(1)
        # Never multiply a hidden target into a statistic; masked_fill first.
        hidden_zero=x.masked_fill(mask,0.)
        mean=hidden_zero.sum(-1,keepdim=True)/count
        centered=(x-mean).masked_fill(mask,0.)
        spread=(centered.square().sum(-1,keepdim=True)/count).sqrt().clamp_min(.1)
        hist=centered/spread
        # Every derived channel is recomputed AFTER masking, using no cached global.
        globalstats=torch.stack([hist.mean(1),hist.std(1,unbiased=False)],-1)
        correlation=hist@hist.transpose(1,2)/l
        correlation=correlation.masked_fill(torch.eye(c,device=x.device,dtype=torch.bool)[None],-1e4)
        vals,ix=correlation.topk(8,dim=-1)
        adj=torch.zeros_like(correlation).scatter(-1,ix,(5*vals).softmax(-1))
        peer=adj@hist
        smoothed=[F.avg_pool1d(F.pad(hist.reshape(n*c,1,l),(k//2,k//2),mode='replicate'),k,stride=1).reshape(n,c,l) for k in [13,73]]
        shared=torch.cat([b['clock'],globalstats],-1)[:,None].expand(-1,c,-1,-1)
        features=torch.cat([hist[...,None],shared,smoothed[0][...,None],smoothed[1][...,None],
            peer[...,None],(hist-peer)[...,None],mask[...,None].to(x.dtype)],-1)
        return features,mean,spread,adj

    def encode(self,b,mask=None):
        features,mean,spread,adj=self.prepare(b,mask);n,c,l,_=features.shape;cfg=self.cfg;d=cfg.width
        tokens=self.projection(features.reshape(n*c,l//cfg.patch,cfg.patch*10));sequences=[]
        for scale in [1,3,6]:
            t=tokens if scale==1 else F.avg_pool1d(tokens.transpose(1,2),scale).transpose(1,2)
            h=self.encnorm(t+self.lstm(t)[0]);sequences.append(h+self.ff(h))
        memory=torch.cat(sequences,1)
        context=self.context(torch.cat([self.embedding.weight[None].expand(n,-1,-1),mean/10,spread],-1)).reshape(n*c,1,d)
        return memory,context,mean,spread,adj

    def reconstruct(self,b,mask):
        memory,context,mean,spread,_=self.encode(b,mask);n,c,l=b['history'].shape;cfg=self.cfg
        step=torch.arange(0,l,cfg.patch,device=memory.device)
        phase=b['clock'][:,None,:, :].expand(-1,c,-1,-1)[:,:,step]
        pos=(step.float()/max(l-1,1))[None,None,:,None].expand(n,c,-1,1)
        zeros=torch.zeros_like(pos);level=(mean/10)[:,:,None,:].expand_as(pos);scale=spread[:,:,None,:].expand_as(pos)
        query=self.future(torch.cat([phase,pos,zeros,zeros,level,scale],-1)).reshape(n*c,len(step),cfg.width)+context
        decoded=self.attention(query,memory,memory,need_weights=False)[0]
        pred=self.reconstruction_head(self.norm(query+decoded)).reshape(n,c,l)
        target=(b['history']-mean)/spread
        return ((pred-target).square()*mask).sum()/mask.sum(),pred,target

    def forward(self,b,mask=None):
        cfg=self.cfg;memory,context,mean,spread,adj=self.encode(b,mask);n,c,_=b['history'].shape
        base=(b['base']-mean)/spread;peerbase=adj@base
        step=torch.arange(0,289,4,device=memory.device)
        phase=b['future'][:,None].expand(-1,c,-1,-1)[:,:,step]
        pos=(step.float()/288)[None,None,:,None].expand(n,c,-1,1)
        level=(mean/10)[:,:,None,:].expand_as(pos);scale=spread[:,:,None,:].expand_as(pos)
        query=self.future(torch.cat([phase,pos,base[:,:,step,None],peerbase[:,:,step,None],level,scale],-1)).reshape(n*c,len(step),cfg.width)+context
        decoded=self.attention(query,memory,memory,need_weights=False)[0]
        raw=self.head(self.norm(query+decoded)).transpose(1,2)
        raw=F.interpolate(raw,size=289,mode='linear',align_corners=True).transpose(1,2).reshape(n,c,289,-1)
        loc=cfg.prior*b['base']+(1-cfg.prior)*mean+raw[...,0]*spread
        if cfg.head=='point':return {'point':loc}
        sigma=((.1+F.softplus(raw[...,1])).clamp_max(2.)*spread).clamp(.03,1.5)
        beta=-.5+.75*torch.sigmoid((loc-np.log(THRESHOLDS[0]))/.8)
        return {'point':loc+beta*sigma.square(),'location':loc,'sigma':sigma}
