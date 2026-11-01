import dataclasses,math,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import scratch_core as acc
from scratch_core import Bank as OriginalBank, Bank as PreviousBank, Config as PreviousConfig
from common import CELLS,THRESHOLDS,KEYS
RECIPES=['single_residual','event_all','event_selective']

class Bank(acc.Bank):
    def __init__(self,data,cutoff,cfg,device,training=True):
        super().__init__(data,cutoff,cfg,device,training)
        raw=data.values[:cutoff]
        daily=np.log1p(raw[288:])-np.log1p(raw[:-288])
        center=np.median(daily,axis=0)
        scale=np.maximum(1.4826*np.median(np.abs(daily-center),axis=0),.15)
        self.event_scale=torch.tensor(scale,device=device,dtype=torch.float32)
        self.occurrence=None
        if training:
            grid=np.asarray(self.origins[:-1])[:,None]+np.arange(289)
            valid=grid<cutoff
            hw=self.hw.cpu().numpy().astype(np.float64)
            weighted=np.broadcast_to(hw,grid.shape)
            counts=np.bincount(grid[valid],weights=weighted[valid],minlength=cutoff)
            self.occurrence=torch.tensor(np.maximum(counts,1e-12),device=device,dtype=torch.float32)

    def batch(self,ids=None,predict=False):
        b=super().batch(ids,predict)
        b['event_scale']=self.event_scale
        if not predict:
            times=self.os[ids,None]+self.h[None,:]
            b['aux_weight']=b['weight']/self.occurrence[times.clamp_max(self.cutoff-1)][:,None,:]
        return b

class Model(acc.Model):
    def __init__(self,cfg,recipe):
        assert recipe in RECIPES
        super().__init__(cfg)
        self.recipe=recipe
        self._features=None
        self.head.register_forward_pre_hook(self._remember_features)
        # All added modules are initialized on CPU, without changing global CPU
        # or CUDA random streams used by original initialization and dropout.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.seed*1000+311)
            self.classifier=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,3))
            nn.init.zeros_(self.classifier[-1].weight)
            nn.init.zeros_(self.classifier[-1].bias)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.seed*1000+617)
            if recipe=='single_residual':
                self.amplitude=nn.Sequential(nn.Linear(128,129),nn.GELU(),nn.Linear(129,1,bias=False))
            else:
                self.amplitude=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,2))
            nn.init.zeros_(self.amplitude[-1].weight)
            if self.amplitude[-1].bias is not None:nn.init.zeros_(self.amplitude[-1].bias)

    def _remember_features(self,module,args):
        self._features=args[0]

    def forward(self,b):
        original=super().forward(b)
        n,c,_=b['x'].shape
        def expand(raw):
            return F.interpolate(raw.transpose(1,2),size=289,mode='linear',align_corners=True).transpose(1,2).reshape(n,c,289,-1)
        logits=expand(self.classifier(self._features))
        probabilities=logits.softmax(-1)
        raw=expand(self.amplitude(self._features))
        scale=b['event_scale'][None,:,None]
        if self.recipe=='single_residual':
            signed=raw[...,0]
            amplitudes=torch.stack([F.softplus(-signed-3),F.softplus(signed-3)],-1)
            correction=scale*signed
        else:
            amplitudes=F.softplus(raw-3)
            # The classifier receives direct gradients only from cross entropy.
            # Shared representations still receive every supervised objective.
            gate=probabilities.detach()
            correction=scale*(gate[...,2]*amplitudes[...,1]-gate[...,0]*amplitudes[...,0])
        correction=correction.clamp(-np.log(1.5),np.log(1.5))
        return dict(original,base_point=original['point'],point=original['point']+correction,
            logits=logits,probabilities=probabilities,amplitudes=amplitudes,correction=correction)

def loss_parts(out,b,cfg,scales,recipe):
    scale=b['event_scale'][None,:,None]
    seasonal_residual=(b['target']-b['base'])/scale
    event=torch.where(seasonal_residual>1,2,torch.where(seasonal_residual < -1,0,1))
    weights=b['aux_weight'].expand_as(b['target'])
    def average(values,mask=None):
        w=weights if mask is None else weights*mask
        return (values*w).sum()/w.sum().clamp_min(1e-12)
    ce=F.cross_entropy(out['logits'].reshape(-1,3),event.reshape(-1),reduction='none').reshape_as(event)
    classification=average(ce)
    # Targets track the current base point, detached so the auxiliary objective
    # cannot reduce its own target by directly moving that base prediction.
    remaining=(b['target']-out['base_point'].detach())/scale
    targets=torch.stack([(-remaining).clamp_min(0),remaining.clamp_min(0)],-1)
    errors=F.smooth_l1_loss(out['amplitudes'],targets,reduction='none',beta=1.)
    masks=[event==0,event==2] if recipe=='event_selective' else [None,None]
    amplitude=.5*sum(average(errors[...,i],masks[i]) for i in range(2))
    primary=acc.loss(out,b,cfg,scales)
    total=primary+.1*classification+.1*amplitude
    return total,dict(primary=primary,classification=classification,amplitude=amplitude)
