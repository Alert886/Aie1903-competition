"""Fold-truncated storage and masked partial-label windows."""
import numpy as np
import torch
from .common import seasonal,metrics

def encode(raw,kind,scale):
    if kind=='log1p': return np.log1p(raw)
    if kind=='sqrt': return np.sqrt(raw)
    return np.arcsinh(raw/scale)


def available_seasonal(raw,origin,how='geometric'):
    """Historical feature only. For unseen clock slots, use a prefix-only level."""
    if origin>=288: return seasonal(raw,origin,how)
    history=np.ascontiguousarray(np.asarray(raw)[:origin])
    if origin<1 or len(history)!=origin: raise ValueError('Missing prefix')
    fallback=history[-1] if how=='naive' else np.exp(np.log(history).mean(0))
    result=np.broadcast_to(fallback,(289,history.shape[1])).copy()
    for h in range(289):
        indexes=np.arange(origin+h-288,-1,-288)
        indexes=indexes[indexes<origin]
        if len(indexes):
            block=history[indexes]
            result[h]=block[0] if how=='naive' else np.exp(np.log(block).mean(0))
    return result


def smooth_profile(a,width=13):
    radius=width//2
    # Each forecast profile is derived entirely from history before its own origin.
    padded=np.pad(a,((0,0),(radius,radius),(0,0)),mode='edge')
    cumulative=np.concatenate([np.zeros_like(padded[:,:1]),padded.cumsum(1)],axis=1)
    return (cumulative[:,width:]-cumulative[:,:-width])/width

class Bank:
    def __init__(self,data,cutoff,cfg,device,scaler=None,prediction_only=False):
        raw=np.array(data.values[:cutoff],copy=True)
        if len(raw)!=cutoff or not np.isfinite(raw).all(): raise ValueError('Missing history')
        # Scales, transforms, and normalizers see only the fold's training prefix.
        scale=np.asarray(scaler['transform_scale']) if scaler and 'transform_scale' in scaler else (np.maximum(np.median(raw,axis=0),1.) if cfg.transform=='asinh' else np.ones(raw.shape[1]))
        encoded=encode(raw,cfg.transform,scale)
        self.scaler=scaler or {'mean':encoded.mean(0).tolist(),'std':np.maximum(encoded.std(0),.1).tolist(),
                              'transform':cfg.transform,'transform_scale':scale.tolist()}
        if self.scaler.get('transform','log1p')!=cfg.transform: raise ValueError('Transform mismatch')
        mean=np.asarray(self.scaler['mean']); std=np.asarray(self.scaler['std'])
        z=(encoded-mean)/std
        self.cfg=cfg; self.cutoff=cutoff; self.device=device
        last=cutoff if cfg.partial_targets else cutoff-289+1
        self.first_origin=cfg.lookback if cfg.early_windows else max(cfg.lookback,288)
        self.origins=list(range(self.first_origin,last,cfg.stride))
        if not self.origins and not prediction_only: raise ValueError('No observed training labels')
        target_origins=[] if prediction_only else self.origins
        self.all_origins=target_origins+[cutoff]
        raw_bases=np.stack([available_seasonal(raw,o) for o in self.all_origins])
        bases=encode(raw_bases,cfg.transform,scale)
        self.scales=None
        if not prediction_only:
            grid=np.asarray(target_origins)[:,None]+np.arange(289)[None,:]
            mask=grid<cutoff
            truth=raw[grid.clip(0,cutoff-1)][mask]
            forecast=raw_bases[:-1][mask]
            self.scales={k:max(float(v),1e-6) for k,v in metrics(truth,forecast).items() if k in ['MAE','RMSE','MAPE','M3','M6']}
            err=(encode(forecast,cfg.transform,scale)-encode(truth,cfg.transform,scale))/std
            self.scales['pinball_scale']=max(float(np.maximum(-cfg.quantile*err,(1-cfg.quantile)*err).mean()),1e-6)
            self.scales['log_mean_center']=float(mean.mean())
            coverage=mask.sum(0)
            horizon_weights=len(target_origins)/np.maximum(coverage,1)
        else: horizon_weights=np.ones(289)
        def tensor(a): return torch.tensor(a,device=device,dtype=torch.float32)
        self.z=tensor(z); self.encoded=tensor(encoded); self.transform_scale=tensor(scale); self.raw=tensor(raw)
        self.mean=tensor(mean); self.std=tensor(std); self.base=tensor(bases)
        self.clock=tensor(data.clock[:cutoff+289])
        self.global_stats=tensor(np.column_stack([z.mean(1),z.std(1)]))
        self.origin_tensor=torch.tensor(self.all_origins,device=device,dtype=torch.long)
        self.history_offsets=torch.arange(-cfg.lookback,0,device=device)
        self.horizon=torch.arange(289,device=device)
        self.horizon_weights=tensor(horizon_weights)
        self.size=len(target_origins)*217
        self.prediction_only=prediction_only
        if cfg.seasonal_context:
            last_profiles=encode(np.stack([available_seasonal(raw,o,'naive') for o in self.all_origins]),cfg.transform,scale)
            self.profiles=tensor(np.stack([(p-mean)/std for p in [bases,smooth_profile(bases),last_profiles,smooth_profile(last_profiles)]],axis=-1))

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
           'mean':self.mean[cells],'std':self.std[cells],'transform_scale':self.transform_scale[cells],
           'future':torch.cat([self.clock[future],(self.horizon.float()/288)[None,:,None].expand(len(index),-1,-1)],dim=-1)}
        if self.cfg.spatial: b['cross']=self.z[history]
        if self.cfg.seasonal_context: b['season_features']=self.profiles[windows[:,None],self.horizon[None,:],cells[:,None]]
        if not predict:
            mask=future<self.cutoff; safe=future.clamp_max(self.cutoff-1)
            b['mask']=mask
            b['yencoded']=torch.where(mask,self.encoded[safe,cells[:,None]],0.)
            b['y']=torch.where(mask,self.raw[safe,cells[:,None]],1.)
            recency=1+self.cfg.recency_weight*(origin.float()-self.first_origin)/max(self.cutoff-self.first_origin,1)
            b['weight']=self.horizon_weights[None,:]*recency[:,None]
        return b
