"""Small raw arrays resident on GPU; vectorized window gathering replaces per-sample Python."""
import numpy as np
import torch
from .common import seasonal,metrics

class Bank:
    def __init__(self,data,cutoff,cfg,device,scaler=None,prediction_only=False):
        raw=np.array(data.values[:cutoff],copy=True)
        if len(raw)!=cutoff: raise ValueError('Missing history')
        logs=np.log1p(raw)
        self.scaler=scaler or {'mean':logs.mean(0).tolist(),'std':np.maximum(logs.std(0),.1).tolist()}
        mean=np.asarray(self.scaler['mean']); std=np.asarray(self.scaler['std'])
        z=(logs-mean)/std
        self.cfg=cfg; self.cutoff=cutoff; self.device=device
        self.origins=list(range(max(cfg.lookback,288),cutoff-289+1,6))
        if not self.origins and not prediction_only: raise ValueError('No complete training windows')
        target_origins=[] if prediction_only else self.origins
        self.all_origins=target_origins+[cutoff]
        bases=np.stack([np.log1p(seasonal(raw,o)) for o in self.all_origins])
        self.scales=None
        if not prediction_only:
            truth=np.concatenate([raw[o:o+289] for o in target_origins])
            forecast=np.concatenate([np.expm1(bases[i]) for i in range(len(target_origins))])
            self.scales={k:max(float(v),1e-6) for k,v in metrics(truth,forecast).items() if k in ['MAE','RMSE','MAPE','M3','M6']}
        def tensor(a): return torch.tensor(a,device=device,dtype=torch.float32)
        self.z=tensor(z); self.logs=tensor(logs); self.raw=tensor(raw)
        self.mean=tensor(mean); self.std=tensor(std); self.base=tensor(bases)
        self.clock=tensor(data.clock[:cutoff+289])
        self.global_stats=tensor(np.column_stack([z.mean(1),z.std(1)]))
        self.origin_tensor=torch.tensor(self.all_origins,device=device,dtype=torch.long)
        self.history_offsets=torch.arange(-cfg.lookback,0,device=device)
        self.horizon=torch.arange(289,device=device)
        self.size=len(target_origins)*217
        self.prediction_only=prediction_only

    def batch(self,index,predict=False):
        if predict:
            cells=index
            windows=torch.full_like(cells,len(self.all_origins)-1)
        else:
            cells=index%217; windows=index//217
        origin=self.origin_tensor[windows]
        history=origin[:,None]+self.history_offsets[None,:]
        future=origin[:,None]+self.horizon[None,:]
        b={'x':self.z[history,cells[:,None]],'clock':self.clock[history],
           'global':self.global_stats[history], 'cell':cells,
           'base':self.base[windows[:,None],self.horizon[None,:],cells[:,None]],
           'mean':self.mean[cells],'std':self.std[cells],
           'future':torch.cat([self.clock[future],(self.horizon.float()/288)[None,:,None].expand(len(index),-1,-1)],dim=-1)}
        if self.cfg.spatial: b['cross']=self.z[history]
        if not predict:
            b['ylog']=self.logs[future,cells[:,None]]; b['y']=self.raw[future,cells[:,None]]
        return b
