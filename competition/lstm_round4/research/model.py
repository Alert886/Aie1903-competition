"""Modular recurrent forecasting. Mechanism adaptations, not full paper reproductions."""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class Config:
    name: str = 'full'
    kind: str = 'lstm'
    lookback: int = 288
    hidden: int = 256
    layers: int = 2
    patch: int = 12
    output_patch: int = 12
    attention: bool = True
    revin: bool = True
    decomposition: bool = True
    spatial: bool = True
    multiscale: bool = True
    seasonal: bool = True
    dropout: float = .1
    input_mask: float = 0.
    loss: str = 'log_mse'
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    precision: str = 'fp32'
    seed: int = 42
    stride: int = 6
    partial_targets: bool = False
    quantile: float = .4
    metric_weight: float = 0.
    peak_weight: float = 0.
    recency_weight: float = 0.
    seasonal_context: bool = False
    scale_weight: float = 0.
    early_windows: bool = False
    transform: str = 'log1p'


    def __post_init__(self):
        assert self.stride in [1,3,6,12] and 0 < self.quantile < 1
        assert min(self.metric_weight,self.peak_weight,self.recency_weight,self.scale_weight)>=0
        assert self.kind in ['lstm','mlstm','transformer','mixer']
        assert self.lookback in [96,144,288] and self.lookback%self.patch==0
        assert self.hidden%4==0 and self.layers>=1 and 0<=self.input_mask<1
        assert self.loss in ['log_mse','balanced','huber','frequency','pinball']
        assert self.precision in ['fp32','bf16']
        assert self.transform in ['log1p','sqrt','asinh']
        if self.scale_weight: assert self.transform=='log1p'
        if self.kind=='mixer': assert not self.multiscale
    def to_dict(self): return asdict(self)

class MatrixMemory(nn.Module):
    """mLSTM stabilized parallel memory equations, independently expressed in PyTorch.

    Beck et al. (2024), arXiv:2405.04517. This omits the full official xLSTM
    block recipe and is reported as a matrix-memory mechanism experiment.
    """
    def __init__(self,hidden,heads=4):
        super().__init__(); self.heads=heads; self.width=hidden//heads
        self.qkv=nn.Linear(hidden,3*hidden)
        self.gates=nn.Linear(hidden,2*heads)
        self.output_gate=nn.Linear(hidden,hidden)
        self.proj=nn.Linear(hidden,hidden)
        with torch.no_grad(): self.gates.bias[heads:].fill_(2.)
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(x).reshape(b,t,3,self.heads,self.width).permute(2,0,3,1,4).unbind(0)
        ing,forget=self.gates(x).reshape(b,t,2,self.heads).permute(2,0,3,1).unbind(0)
        accumulated=F.logsigmoid(forget).cumsum(-1)
        log_weight=accumulated.unsqueeze(-1)-accumulated.unsqueeze(-2)+ing.unsqueeze(-2)
        future=torch.ones(t,t,dtype=torch.bool,device=x.device).triu(1)
        log_weight=log_weight.masked_fill(future,float('-inf'))
        shift=log_weight.amax(-1,keepdim=True)
        memory_weights=(q @ k.transpose(-1,-2))/math.sqrt(self.width)*torch.exp(log_weight-shift)
        denominator=torch.maximum(memory_weights.sum(-1,keepdim=True).abs(),torch.exp(-shift))
        read=(memory_weights @ v)/(denominator+1e-6)
        read=read.transpose(1,2).reshape(b,t,d)
        return self.proj(read*torch.sigmoid(self.output_gate(x)))

class Block(nn.Module):
    def __init__(self,cfg,tokens):
        super().__init__(); h=cfg.hidden; self.kind=cfg.kind
        self.norm1=nn.LayerNorm(h); self.norm2=nn.LayerNorm(h)
        if cfg.kind=='lstm': self.sequence=nn.LSTM(h,h,batch_first=True)
        elif cfg.kind=='mlstm': self.sequence=MatrixMemory(h)
        elif cfg.kind=='transformer': self.sequence=nn.MultiheadAttention(h,4,dropout=cfg.dropout,batch_first=True)
        else: self.sequence=nn.Sequential(nn.Linear(tokens,tokens),nn.GELU(),nn.Linear(tokens,tokens))
        self.ff=nn.Sequential(nn.Linear(h,h*2),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(h*2,h))
        self.drop=nn.Dropout(cfg.dropout)
    def forward(self,x):
        z=self.norm1(x)
        if self.kind=='lstm': z=self.sequence(z)[0]
        elif self.kind=='transformer': z=self.sequence(z,z,z,need_weights=False)[0]
        elif self.kind=='mixer': z=self.sequence(z.transpose(1,2)).transpose(1,2)
        else: z=self.sequence(z)
        x=x+self.drop(z)
        return x+self.drop(self.ff(self.norm2(x)))

class Forecaster(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg; h=cfg.hidden
        features=5+(4 if cfg.decomposition else 0)+(8 if cfg.spatial else 0)
        self.spatial=nn.Linear(217,8,bias=False) if cfg.spatial else None
        self.embedding=nn.Embedding(217,16)
        self.patch_projection=nn.Linear(features*cfg.patch,h)
        self.position=nn.Parameter(torch.randn(1,cfg.lookback//cfg.patch,h)*.02)
        self.scale_embedding=nn.Parameter(torch.randn(3,h)*.02)
        self.blocks=nn.ModuleList([Block(cfg,cfg.lookback//cfg.patch) for _ in range(cfg.layers)])
        self.encoder_norm=nn.LayerNorm(h)
        self.context=nn.Linear(18,h)  # identity + window mean/std in fold-normalized units
        if cfg.attention:
            self.future_projection=nn.Linear(7 if cfg.seasonal_context else 3,h)
            self.forecast_position=nn.Parameter(torch.randn(1,math.ceil(289/cfg.output_patch),h)*.02)
            self.cross_attention=nn.MultiheadAttention(h,4,dropout=cfg.dropout,batch_first=True)
            self.decoder_norm=nn.LayerNorm(h)
            self.head=nn.Sequential(nn.Linear(h,h*2),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(h*2,cfg.output_patch))
        else:
            self.head=nn.Sequential(nn.Linear(h,h*2),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(h*2,289))
        if cfg.seasonal:
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self,b):
        cfg=self.cfg
        hist=b['x']
        wm=hist.mean(1,keepdim=True); ws=hist.std(1,keepdim=True,unbiased=False).clamp_min(.1)
        norm=(hist-wm)/ws if cfg.revin else hist
        if self.training and cfg.input_mask:
            norm=norm.masked_fill(torch.rand_like(norm)<cfg.input_mask,0.)
        features=[norm[:,:,None],b['clock'],b['global']]
        if cfg.decomposition:
            for kernel in [13,73]:
                smooth=F.avg_pool1d(F.pad(norm[:,None,:],(kernel//2,kernel//2),mode='replicate'),kernel,stride=1).squeeze(1)
                features.extend([smooth[:,:,None],(norm-smooth)[:,:,None]])
        if self.spatial is not None: features.append(self.spatial(b['cross']))
        raw=torch.cat(features,dim=-1)
        raw=raw.reshape(len(hist),cfg.lookback//cfg.patch,-1)
        embedded=self.patch_projection(raw)+self.position
        sequences=[]
        for index,scale in enumerate([1,3,6] if cfg.multiscale else [1]):
            x=embedded if scale==1 else F.avg_pool1d(embedded.transpose(1,2),scale,ceil_mode=True).transpose(1,2)
            x=x+self.scale_embedding[index]
            for block in self.blocks: x=block(x)
            sequences.append(self.encoder_norm(x))
        context=self.context(torch.cat([self.embedding(b['cell']),wm,ws],dim=-1))
        if cfg.attention:
            future=torch.cat([b['future'],b['season_features']],dim=-1) if cfg.seasonal_context else b['future']
            query=self.future_projection(future[:,::cfg.output_patch])+self.forecast_position+context[:,None,:]
            memory=torch.cat(sequences,dim=1)
            decoded=self.cross_attention(query,memory,memory,need_weights=False)[0]
            output=self.head(self.decoder_norm(decoded+query)).flatten(1)[:,:289]
        else:
            state=torch.stack([x[:,-1] for x in sequences]).mean(0)+context
            output=self.head(state)
        factor=b['std'][:,None]*(ws if cfg.revin else 1.)
        center=b['base'] if cfg.seasonal else b['mean'][:,None]+(wm*b['std'][:,None] if cfg.revin else 0.)
        return output*factor+center

def decode(encoded,b,cfg):
    """Invert the registered target transform; clipping enforces nonnegative flow."""
    if cfg.transform=='log1p': value=torch.expm1(encoded)
    elif cfg.transform=='sqrt': value=encoded.clamp_min(0).square()
    else: value=torch.sinh(encoded)*b['transform_scale'][:,None]
    return value.clamp_min(0)


def loss_fn(pred,b,cfg,scales):
    """Known labels only. Hor. inverse coverage keeps partial-window losses balanced."""
    mask=b.get('mask',torch.ones_like(pred,dtype=torch.bool))
    target=b['yencoded']
    err=torch.where(mask,(pred-target)/b['std'][:,None],torch.zeros_like(pred))
    weight=b.get('weight',torch.ones_like(pred))*mask
    weight=weight*(1+cfg.peak_weight*(b['y']>=1e6))
    if cfg.scale_weight:
        # Mean log flow is computed from the training fold, not future labels.
        weight=weight*torch.exp(cfg.scale_weight*(b['mean'][:,None]-scales['log_mean_center'])).clamp(.25,4)
    def avg(value,subset=None):
        w=weight if subset is None else weight*subset
        return (value*w).sum()/w.sum().clamp_min(1e-8)
    if cfg.loss=='log_mse': primary=avg(err.square())
    elif cfg.loss=='huber': primary=avg(F.huber_loss(err,torch.zeros_like(err),delta=1.,reduction='none'))
    elif cfg.loss=='pinball':
        primary=avg(torch.maximum(-cfg.quantile*err,(1-cfg.quantile)*err))
    elif cfg.loss=='frequency':
        if cfg.partial_targets: raise ValueError('Fourier loss not defined on missing targets')
        primary=.8*avg(err.square())+.2*torch.fft.rfft(err,dim=-1,norm='ortho').abs().mean()
    else: primary=err.sum()*0
    if cfg.loss=='balanced' or cfg.metric_weight:
        # Mask before nonlinear operations. Unknown targets never affect loss or gradient.
        encoded=torch.where(mask,pred,torch.zeros_like(pred))
        value=decode(encoded,b,cfg)
        truth=b['y'].clamp_min(1)
        e=(value-truth).abs()
        terms=[avg(e)/scales['MAE'],torch.sqrt(avg(e.square())+1e-12)/scales['RMSE'],
               avg(e/truth)*100/scales['MAPE']]
        for name,threshold in [('M3',3e5),('M6',1e6)]:
            selected=(truth>=threshold)&mask
            terms.append(avg(e/truth,selected)*100/scales[name] if selected.any() else e.sum()*0)
        metric=sum(terms)/5
        if cfg.loss=='balanced': return metric
        # Dimensionless calibration uses training-only seasonal error.
        return primary/scales['pinball_scale']+cfg.metric_weight*metric
    return primary
