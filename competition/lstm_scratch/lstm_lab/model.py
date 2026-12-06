from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from .core import HORIZON, seasonal

@dataclass
class Config:
    model: str = 'basic'
    lookback: int = 288
    hidden: int = 64
    layers: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    stride: int = 6
    seed: int = 42
    loss: str = 'log_mse'
    time_features: bool = True
    cell_embedding: bool = True
    seasonal_residual: bool = True
    global_features: bool = True

    def __post_init__(self):
        if self.model not in ('basic','enhanced','linear') or self.loss not in ('log_mse','balanced'):
            raise ValueError('Unknown model or loss')
        if min(self.lookback,self.hidden,self.layers,self.batch_size,self.stride) < 1 or self.lr <= 0:
            raise ValueError('Invalid configuration')
    def to_dict(self): return asdict(self)

class Windows(Dataset):
    def __init__(self, values, clock, cutoff, cfg, prediction=False, scaler=None):
        self.cfg, self.cutoff = cfg, int(cutoff)
        # The slice is the information boundary. No hidden future values are retained.
        self.raw = np.array(values[:cutoff], dtype=np.float64, copy=True)
        if len(self.raw) != cutoff or cutoff < max(cfg.lookback,288): raise ValueError('Insufficient history')
        log = np.log1p(self.raw)
        if scaler is None:
            self.mean, self.std = log.mean(axis=0), np.maximum(log.std(axis=0),0.1)
        else:
            self.mean, self.std = np.array(scaler['mean']), np.array(scaler['std'])
        self.z = ((log-self.mean)/self.std).astype('float32')
        self.log = log.astype('float32')
        self.clock = np.array(clock[:cutoff+HORIZON],dtype='float32')
        self.global_stats = np.column_stack([self.z.mean(axis=1),self.z.std(axis=1)]).astype('float32')
        self.n = self.raw.shape[1]
        if prediction:
            self.origins = [cutoff]
        else:
            # h=288 is included: j+289 <= cutoff, never j+288 <= cutoff.
            self.origins = list(range(max(cfg.lookback,288), cutoff-HORIZON+1, cfg.stride))
            if not self.origins: raise ValueError('No complete training windows')
        self.prediction = prediction
        self.bases = {o:np.log1p(seasonal(self.raw,o)).astype('float32') for o in self.origins}

    @property
    def scaler(self): return {'mean':self.mean.tolist(), 'std':self.std.tolist()}
    def __len__(self): return len(self.origins)*self.n
    def __getitem__(self,index):
        o, c = self.origins[index//self.n], index%self.n
        span = slice(o-self.cfg.lookback,o)
        features = [self.z[span,c,None]]
        enhanced = self.cfg.model == 'enhanced'
        if enhanced and self.cfg.time_features: features.append(self.clock[span])
        if enhanced and self.cfg.global_features: features.append(self.global_stats[span])
        future = np.column_stack([self.clock[o:o+HORIZON],np.arange(HORIZON,dtype='float32')/(HORIZON-1)])
        if not self.cfg.time_features: future[:,:2] = 0
        sample = dict(x=np.concatenate(features,axis=1), future=future, cell=np.int64(c),
                      base=self.bases[o][:,c], mean=np.float32(self.mean[c]), std=np.float32(self.std[c]))
        if not self.prediction:
            sample['ylog'] = self.log[o:o+HORIZON,c].copy()
            sample['y'] = self.raw[o:o+HORIZON,c].astype('float32')
        return sample

class ForecastNet(nn.Module):
    def __init__(self,cfg,n_cells=217):
        super().__init__(); self.cfg=cfg
        enhanced = cfg.model=='enhanced'
        features = 1 + (2*int(cfg.time_features)+2*int(cfg.global_features) if enhanced else 0)
        if cfg.model=='linear':
            self.linear=nn.Linear(cfg.lookback,HORIZON)
        else:
            self.encoder=nn.LSTM(features,cfg.hidden,cfg.layers,batch_first=True,
                                 dropout=0.1 if cfg.layers>1 else 0)
            if enhanced:
                self.embedding=nn.Embedding(n_cells,8) if cfg.cell_embedding else None
                self.head=nn.Sequential(nn.Linear(cfg.hidden+3+(8 if self.embedding else 0),64),nn.GELU(),nn.Linear(64,1))
                if cfg.seasonal_residual:
                    nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
            else: self.head=nn.Linear(cfg.hidden,HORIZON)
    def forward(self,b):
        if self.cfg.model=='linear': output=self.linear(b['x'].squeeze(-1))
        else:
            _,(h,_) = self.encoder(b['x']); state=h[-1]
            if self.cfg.model=='enhanced':
                parts=[state[:,None,:].expand(-1,HORIZON,-1),b['future']]
                if self.embedding is not None: parts.append(self.embedding(b['cell'])[:,None,:].expand(-1,HORIZON,-1))
                output=self.head(torch.cat(parts,dim=-1)).squeeze(-1)
            else: output=self.head(state)
        center = b['base'] if self.cfg.model=='enhanced' and self.cfg.seasonal_residual else b['mean'][:,None]
        return output*b['std'][:,None]+center

def raw_prediction(log_values):
    # Clip only at zero. Nonfinite high outputs fail validation instead of being hidden.
    return torch.expm1(log_values).clamp_min(0)

def objective(logp,b,cfg,scales):
    if cfg.loss=='log_mse': return (((logp-b['ylog'])/b['std'][:,None])**2).mean()
    p=raw_prediction(logp); y=b['y']; e=(p-y).abs()
    terms=[e.mean()/scales['MAE'],torch.sqrt((e*e).mean()+1e-12)/scales['RMSE'],(e/y).mean()*100/scales['MAPE']]
    for k,threshold in [('M3',3e5),('M6',1e6)]:
        mask=y>=threshold
        # An absent batch mask contributes zero, never a fabricated denominator.
        terms.append((e[mask]/y[mask]).mean()*100/scales[k] if mask.any() else e.sum()*0)
    return sum(terms)/5
