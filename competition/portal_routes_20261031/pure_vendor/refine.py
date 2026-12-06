import dataclasses,math,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import scratch_core as acc
from scratch_core import Bank as OriginalBank, Bank as PreviousBank, Config as PreviousConfig
from common import CELLS,THRESHOLDS,KEYS
class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg.width
        self.embedding=nn.Embedding(CELLS,12)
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
