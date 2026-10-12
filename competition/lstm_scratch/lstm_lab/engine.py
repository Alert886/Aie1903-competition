from __future__ import annotations
import copy
import gc
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from .core import HORIZON, DEV, AUDIT, FINAL, METRICS, Budget, metrics, ratios, seasonal, write_json, read_json, environment
from .model import Config, Windows, ForecastNet, objective, raw_prediction

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize()

def to_device(b,device): return {k:v.to(device,non_blocking=True) for k,v in b.items()}

def loader(ds,batch,shuffle=False,seed=42):
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0,drop_last=False,
                      generator=torch.Generator().manual_seed(seed),pin_memory=torch.cuda.is_available())

@torch.no_grad()
def infer(model,ds,device,batch=256):
    model.eval(); pieces=[]
    for b in loader(ds,batch): pieces.append(raw_prediction(model(to_device(b,device))).cpu().numpy())
    p=np.concatenate(pieces,axis=0).T.astype('float64')
    if p.shape != (HORIZON,ds.n) or not np.isfinite(p).all() or (p<0).any(): raise ValueError('Invalid forecast')
    return p

def training_scales(ds):
    # Constants are computed from this fold's training windows only.
    truth=np.concatenate([ds.raw[o:o+HORIZON] for o in ds.origins])
    pred=np.concatenate([np.expm1(ds.bases[o].astype('float64')) for o in ds.origins])
    s=metrics(truth,pred)
    if any(s[k] is None for k in METRICS): raise ValueError('Training masks lack required observations')
    return {k:max(float(s[k]),1e-6) for k in METRICS}

def save_checkpoint(path,model,cfg,scaler,origin,epoch,data,optimizer=None,history=None,best=None,bad=0):
    obj={'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'config':cfg.to_dict(),
         'scaler':scaler,'origin':origin,'epoch':epoch,'data':data.fingerprint,
         'history':history or [],'best':best,'bad':bad,'n_cells':len(data.columns)}
    if optimizer is not None:
        obj['optimizer']=optimizer.state_dict(); obj['torch_rng']=torch.get_rng_state()
        if torch.cuda.is_available(): obj['cuda_rng']=torch.cuda.get_rng_state_all()
    temp=Path(path).with_suffix('.tmp'); torch.save(obj,temp); temp.replace(path)

def load_model(path,device,data):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved['data']!=data.fingerprint: raise ValueError('Checkpoint belongs to different data')
    cfg=Config(**saved['config']); model=ForecastNet(cfg,saved['n_cells'])
    model.load_state_dict(saved['state_dict']); model.to(device); model.eval()
    return model,saved

def train(data,cfg,origin,out,device='cuda',epochs=25,patience=12,reference=None,
          fixed_epochs=False,resume=False,budget=None,max_batches=None):
    if origin not in DEV and not fixed_epochs: raise ValueError('Audit/final training must use frozen fixed epochs')
    if origin in (AUDIT,FINAL) and reference is not None: raise ValueError('No final labels may select checkpoints')
    out=Path(out)
    if out.exists() and not resume: raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    seed_all(cfg.seed)
    if str(device).startswith('cuda'): torch.cuda.reset_peak_memory_stats()
    ds=Windows(data.values,data.clock,origin,cfg)
    val=Windows(data.values,data.clock,origin,cfg,prediction=True,scaler=ds.scaler)
    model=ForecastNet(cfg,len(data.columns)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    scales=training_scales(ds)
    if not fixed_epochs and reference is None:
        reference=metrics(data.values[origin:origin+HORIZON],seasonal(data.values,origin))
        ref_name='seasonal_proxy_only'
    else: ref_name='frozen_fixed_epochs' if fixed_epochs else 'current_fusion'
    history=[]; best=float('inf'); bad=0; start_epoch=0
    if resume and (out/'last.pt').exists():
        saved=torch.load(out/'last.pt',map_location=device,weights_only=True)
        if saved['data']!=data.fingerprint or saved['config']!=cfg.to_dict() or saved['origin']!=origin:
            raise ValueError('Resume metadata mismatch')
        model.load_state_dict(saved['state_dict']); opt.load_state_dict(saved['optimizer'])
        history=saved['history']; best=saved['best']; bad=saved['bad']; start_epoch=saved['epoch']
        torch.set_rng_state(saved['torch_rng'].cpu())
        if 'cuda_rng' in saved and str(device).startswith('cuda'): torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
    meta={'config':cfg.to_dict(),'origin':origin,'forecast_start':str(data.timestamps[origin]),
          'forecast_end':str(data.timestamps[origin+HORIZON-1]),'data':data.fingerprint,
          'environment':environment(),'samples':len(ds),'reference':ref_name,'loss_scales':scales,
          'fixed_epochs':fixed_epochs,'max_epochs':epochs,'max_batches_per_epoch':max_batches}
    if (out/'meta.json').exists() and read_json(out/'meta.json')['environment']['code_sha256']!=meta['environment']['code_sha256']:
        raise ValueError('Code changed; use a new run directory')
    write_json(out/'meta.json',meta)
    started=time.perf_counter(); batch=cfg.batch_size
    for epoch in range(start_epoch+1,epochs+1):
        if bad>=patience and not fixed_epochs: break
        if budget: budget.check()
        model.train(); total=0.; count=0; t=time.perf_counter()
        rollback_model=copy.deepcopy(model.state_dict())
        rollback_opt=copy.deepcopy(opt.state_dict())
        while True:
            total=0.; count=0
            try:
                for bi,b in enumerate(loader(ds,batch,True,cfg.seed+epoch)):
                    if max_batches is not None and bi>=max_batches: break
                    if budget: budget.check()
                    b=to_device(b,device); opt.zero_grad(set_to_none=True)
                    loss=objective(model(b),b,cfg,scales)
                    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
                    total+=float(loss.detach())*len(b['cell']); count+=len(b['cell'])
                break
            except torch.cuda.OutOfMemoryError:
                if batch<=1: raise
                batch//=2; opt.zero_grad(set_to_none=True)
                model.load_state_dict(rollback_model); opt.load_state_dict(rollback_opt)
                b=None; loss=None; gc.collect(); torch.cuda.empty_cache()
                meta['effective_batch_size']=batch; write_json(out/'meta.json',meta)
                print('OOM_RETRY_EPOCH',epoch,'batch_size',batch,flush=True)
        del rollback_model,rollback_opt
        if count==0: raise ValueError('No batches trained')
        sync(device)
        row={'epoch':epoch,'train_loss':total/count,'seconds':time.perf_counter()-t}
        if fixed_epochs:
            improvement=True; value=total/count
        else:
            p=infer(model,val,device,batch); score=metrics(data.values[origin:origin+HORIZON],p)
            value=float(ratios(score,reference).mean()); row.update(score); row['selection_ratio']=value
            improvement=value<best-1e-8
        if improvement:
            best=value; bad=0
            save_checkpoint(out/'best.pt',model,cfg,ds.scaler,origin,epoch,data)
        else: bad+=1
        history.append(row)
        save_checkpoint(out/'last.pt',model,cfg,ds.scaler,origin,epoch,data,opt,history,best,bad)
        write_json(out/'history.json',history)
        print(f'{out.name} origin={origin} epoch={epoch} loss={total/count:.5f} selection={value:.5f}',flush=True)
    model,saved=load_model(out/'best.pt',device,data)
    p=infer(model,val,device,batch)
    np.save(out/'prediction.npy',p)
    summary={'origin':origin,'best_epoch':saved['epoch'],'parameters':sum(x.numel() for x in model.parameters()),
             'session_seconds':time.perf_counter()-started,'epochs_completed':len(history),'config':cfg.to_dict(),
             'reference':ref_name,'scores':None if fixed_epochs else metrics(data.values[origin:origin+HORIZON],p),
             'peak_allocated_bytes':torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None}
    write_json(out/'summary.json',summary)
    del model,opt,ds,val; gc.collect()
    if str(device).startswith('cuda'): torch.cuda.empty_cache()
    return summary

def train_with_oom_retry(*args,**kwargs):
    cfg=kwargs['cfg']; base=Path(kwargs['out'])
    while True:
        try: return train(*args,**kwargs)
        except torch.cuda.OutOfMemoryError:
            if cfg.batch_size<=1: raise
            cfg=copy.deepcopy(cfg); cfg.batch_size//=2
            kwargs['cfg']=cfg; kwargs['out']=base.with_name(base.name+f'_batch{cfg.batch_size}'); kwargs['resume']=False
            gc.collect(); torch.cuda.empty_cache()

def checkpoint_prediction(data,path,origin,device):
    model,saved=load_model(path,device,data)
    if saved['origin']!=origin: raise ValueError('Refit a model for this origin; do not reuse a future checkpoint')
    cfg=Config(**saved['config']); ds=Windows(data.values,data.clock,origin,cfg,True,saved['scaler'])
    return infer(model,ds,device,cfg.batch_size)
