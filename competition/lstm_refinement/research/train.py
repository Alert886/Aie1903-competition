import copy
import gc
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .common import DEV, AUDIT, FINAL, code_hash, seed_all, sync, write_json, read_json, decision, metrics, reference
from .model import Config, Forecaster, loss_fn
from .data import Bank

def identity(cfg):
    return cfg.name+'_'+hashlib.sha256(json.dumps(cfg.to_dict(),sort_keys=True).encode()).hexdigest()[:10]

def checkpoint(path,model,cfg,bank,origin,epoch,data,**extra):
    saved={'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'config':cfg.to_dict(),
           'scaler':bank.scaler,'origin':origin,'epoch':epoch,'data':data.fingerprint,'code_sha256':code_hash(),**extra}
    temp=Path(path).with_suffix('.tmp'); torch.save(saved,temp); temp.replace(path)

def load(path,data,device):
    # Match training arithmetic even for a fresh CLI inference process.
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved['data']!=data.fingerprint or saved['code_sha256']!=code_hash(): raise ValueError('Checkpoint identity changed')
    cfg=Config(**saved['config']); model=Forecaster(cfg).to(device)
    model.load_state_dict(saved['state_dict']); model.eval()
    return model,saved

@torch.no_grad()
def infer(model,bank,batch_size=256):
    model.eval(); values=[]
    for start in range(0,217,batch_size):
        index=torch.arange(start,min(start+batch_size,217),device=bank.device)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=bank.device=='cuda' and model.cfg.precision=='bf16'):
            logp=model(bank.batch(index,True))
        values.append(torch.expm1(logp.float()).clamp_min(0).cpu().numpy())
    pred=np.concatenate(values).T.astype('float64')
    if pred.shape!=(289,217) or not np.isfinite(pred).all(): raise FloatingPointError('Invalid forecast')
    return pred

def predict(data,path,device='cuda'):
    model,saved=load(path,data,device)
    bank=Bank(data,saved['origin'],Config(**saved['config']),device,saved['scaler'],True)
    return infer(model,bank)

def train(data,cfg,origin,out,device,epochs,budget=None,fixed=False,max_batches=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if origin not in DEV and not fixed: raise ValueError('Only development origins may select epochs')
    if (out/'summary.json').exists():
        old=read_json(out/'summary.json')
        if old['config']!=cfg.to_dict() or old['code_sha256']!=code_hash() or old['data']!=data.fingerprint or old['origin']!=origin or old['fixed_epochs']!=fixed or old['max_batches']!=max_batches:
            raise ValueError('Cannot reuse changed run')
        if old['epochs_completed']>=epochs or (old['early_stopped'] and not fixed): return old
    seed_all(cfg.seed)
    if device=='cuda': torch.cuda.reset_peak_memory_stats()
    bank=Bank(data,origin,cfg,device)
    model=Forecaster(cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    rows=[]; best=float('inf'); bad=0; start_epoch=0; batch_size=cfg.batch_size
    if (out/'last.pt').exists():
        saved=torch.load(out/'last.pt',map_location=device,weights_only=True)
        if saved['config']!=cfg.to_dict() or saved['code_sha256']!=code_hash() or saved['data']!=data.fingerprint or saved['origin']!=origin or saved['fixed_epochs']!=fixed or saved['max_batches']!=max_batches:
            raise ValueError('Resume identity changed')
        model.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer'])
        rows=saved['history']; best=saved['best']; bad=saved['bad']; start_epoch=saved['epoch']; batch_size=saved['batch_size']
        torch.set_rng_state(saved['rng'].cpu())
        if device=='cuda': torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
    ref=None if fixed else reference(data,origin)
    meta={'config':cfg.to_dict(),'origin':origin,'data':data.fingerprint,'code_sha256':code_hash(),
          'samples':bank.size,'fixed_epochs':fixed,'max_epochs':epochs,'max_batches':max_batches,
          'scaler':bank.scaler,'loss_scales':bank.scales,'torch':torch.__version__,'cuda':torch.version.cuda,
          'parameters':sum(p.numel() for p in model.parameters()),'pretrained':False,'batch_backend':'vectorized resident GPU arrays'}
    write_json(out/'meta.json',meta)
    start=time.perf_counter()
    for epoch in range(start_epoch+1,epochs+1):
        if bad>=12 and not fixed: break
        if budget: budget.check()
        model.train()
        initial_model=copy.deepcopy(model.state_dict()); initial_optimizer=copy.deepcopy(optimizer.state_dict())
        rng=torch.get_rng_state(); cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else []
        epoch_start=time.perf_counter()
        while True:
            total=torch.zeros((),device=device); count=0
            generator=torch.Generator(device=device).manual_seed(cfg.seed+epoch)
            indices=torch.randperm(bank.size,device=device,generator=generator)
            try:
                for bi,begin in enumerate(range(0,bank.size,batch_size)):
                    if max_batches is not None and bi>=max_batches: break
                    if budget and bi%10==0: budget.check()
                    ix=indices[begin:begin+batch_size]
                    b=bank.batch(ix); optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device=='cuda' and cfg.precision=='bf16'):
                        logp=model(b)
                    value=loss_fn(logp.float(),b,cfg,bank.scales)
                    if not torch.isfinite(value): raise FloatingPointError('Nonfinite training loss')
                    value.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step(); total+=value.detach()*len(ix); count+=len(ix)
                break
            except torch.cuda.OutOfMemoryError:
                if batch_size<=1: raise
                batch_size//=2; optimizer.zero_grad(set_to_none=True)
                model.load_state_dict(initial_model); optimizer.load_state_dict(initial_optimizer)
                torch.set_rng_state(rng)
                if device=='cuda': torch.cuda.set_rng_state_all(cuda_rng)
                b=None; value=None; gc.collect(); torch.cuda.empty_cache()
                print('OOM_RETRY',cfg.name,origin,epoch,batch_size,flush=True)
        del initial_model,initial_optimizer
        sync(device)
        row={'epoch':epoch,'train_loss':float(total)/count,'train_seconds':time.perf_counter()-epoch_start,'batch_size':batch_size}
        value=row['train_loss']
        if not fixed:
            pred=infer(model,bank,batch_size)
            score=metrics(data.values[origin:origin+289],pred)
            row.update(score); value=decision(score,ref)['relative_mean']; row['selection_ratio']=value
        improved=fixed or value<best-1e-8
        if improved:
            best=value; bad=0; checkpoint(out/'best.pt',model,cfg,bank,origin,epoch,data,fixed_epochs=fixed,max_batches=max_batches)
        else: bad+=1
        rows.append(row)
        checkpoint(out/'last.pt',model,cfg,bank,origin,epoch,data,optimizer=optimizer.state_dict(),history=rows,
                   best=best,bad=bad,batch_size=batch_size,rng=torch.get_rng_state(),
                   fixed_epochs=fixed,max_batches=max_batches,
                   cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else [])
        write_json(out/'history.json',rows)
        print(f'{cfg.name} origin={origin} epoch={epoch} loss={row["train_loss"]:.5f} selection={value:.5f} batch={batch_size}',flush=True)
    best_model,saved=load(out/'best.pt',data,device)
    pred=infer(best_model,bank,batch_size); np.save(out/'prediction.npy',pred)
    summary={**meta,'best_epoch':saved['epoch'],'epochs_completed':len(rows),'early_stopped':bad>=12 and not fixed,
             'session_seconds':time.perf_counter()-start,'training_epoch_seconds':sum(r['train_seconds'] for r in rows),
             'scores':None if fixed else metrics(data.values[origin:origin+289],pred),
             'peak_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None}
    write_json(out/'summary.json',summary)
    del best_model,model,bank,optimizer; gc.collect()
    if device=='cuda': torch.cuda.empty_cache()
    return summary
