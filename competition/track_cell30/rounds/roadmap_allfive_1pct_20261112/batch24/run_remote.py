"""Same frozen latent head, expanded real-entity training population only."""
import frozen_core as core
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent

def cache(model,history,o):
    n=len(history);meta=core.read(HERE/'inputs'/f'{o}.json')
    for name,digest in meta['cache_references'].items():assert core.sha(HERE/'inputs'/name)==digest
    with np.load(HERE/'inputs'/f'{o}_target_cache.npz',allow_pickle=False) as f:old={k:f[k].copy() for k in f.files}
    cuts=np.rint(np.linspace(128,n-256,32)).astype(int);multiplicity=np.zeros(n,dtype=int)
    for cut in cuts:multiplicity[cut:cut+128]+=1
    assert old['h'].shape==(960,1280) and np.array_equal(old['context_cuts'],np.repeat(cuts,30))
    for i,(cut,cell) in enumerate(zip(old['context_cuts'],old['cells'])):
        np.testing.assert_array_equal(old['target'][i],history[cut:cut+128,cell].astype(np.float32))
    contexts=[];ys=[];weights=[];labels=[];cells=[];origins=[]
    for cut in cuts:
        for cell in range(30,217):
            contexts.append(history[:cut,cell].astype(np.float32));ys.append(history[cut:cut+128,cell]);weights.append(1/multiplicity[cut:cut+128]);labels.append(np.arange(cut,cut+128));cells.append(cell);origins.append(cut)
    print('ENCODE_ADDITIONAL',o,len(contexts),'cases; reuse960targetcases',flush=True)
    h,base,scale=core.predict128(model,contexts)
    arrays={key:old[key].copy() for key in ('val_h','val_base','val_scale','val_target','val_label_rows_weekday')}
    extra={'h':h,'base':base,'scale':scale,'target':np.stack(ys).astype(np.float32),'weight':np.stack(weights).astype(np.float32),
        'label_rows_weekday':np.stack(labels),'cells':np.array(cells),'context_cuts':np.array(origins)}
    arrays.update({key:np.concatenate([old[key],value]) for key,value in extra.items()})
    assert arrays['h'].shape==(6944,1280) and arrays['label_rows_weekday'].max()<arrays['val_label_rows_weekday'].min()
    np.testing.assert_array_equal(arrays['val_target'],history[-128:,:30].T.astype(np.float32))
    np.savez_compressed(HERE/'trained'/f'{o}_training_cache.npz',**arrays)
    return arrays

def train_head(arrays,o):
    torch.manual_seed(1903);rng=np.random.default_rng(1903);device='cuda'
    tensors={k:torch.tensor(arrays[k],device=device) for k in ('h','base','scale','target','weight')}
    h,base,scale,y,w=[tensors[k] for k in ('h','base','scale','target','weight')]
    target=np.flatnonzero(arrays['cells']<30);aux=np.flatnonzero(arrays['cells']>=30)
    assert len(target)==960 and len(aux)==5984
    th=h[target];ah=h[aux];mean=(th.mean(0)+ah.mean(0))/2
    variance=((th-mean).square().mean(0)+(ah-mean).square().mean(0))/2
    head=core.Head(mean,variance.sqrt().clamp_min(.1)).to(device)
    assert sum(p.numel() for p in head.parameters())==15360
    with torch.no_grad():assert torch.equal(base+head(h)*scale[:,None,None],base)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01);curve=[]
    for step in range(100):
        ix=np.r_[rng.choice(target,32,replace=False),rng.choice(aux,32,replace=False)];idx=torch.as_tensor(ix,device=device)
        prediction=base[idx]+head(h[idx])*scale[idx,None,None];value=core.objective(prediction,y[idx],w[idx])
        assert torch.isfinite(value);optimizer.zero_grad(set_to_none=True);value.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.);assert torch.isfinite(norm);optimizer.step()
        if step in (0,24,49,74,99):
            curve.append({'step':step+1,'balanced_training_loss':float(value.detach()),'gradient_norm_before_clip':float(norm)})
            print('TRAIN_BALANCED_HEAD',o,step+1,round(curve[-1]['balanced_training_loss'],6),flush=True)
    vh=torch.tensor(arrays['val_h'],device=device);vb=torch.tensor(arrays['val_base'],device=device);vs=torch.tensor(arrays['val_scale'],device=device);vy=torch.tensor(arrays['val_target'],device=device)
    with torch.no_grad():
        pred=vb+head(vh)*vs[:,None,None];weight=torch.ones_like(vy,dtype=torch.float64)
        old=float(core.objective(vb.double(),vy.double(),weight));new=float(core.objective(pred.double(),vy.double(),weight))
    assert np.isfinite(old) and np.isfinite(new) and all(torch.isfinite(p).all() for p in head.parameters())
    used=bool(new<=old)
    np.savez_compressed(HERE/'trained'/f'{o}_head.npz',a_weight=head.a.weight.detach().cpu().numpy(),b_weight=head.b.weight.detach().cpu().numpy(),
        b_bias=head.b.bias.detach().cpu().numpy(),h_mean=head.h_mean.cpu().numpy(),h_std=head.h_std.cpu().numpy())
    report={'steps':100,'parameters':15360,'train_cases':len(h),'target_cases':len(target),'aux_cases':len(aux),
        'unique_training_time_rows':len(np.unique(arrays['label_rows_weekday'])),'training_max_label_original':int(arrays['label_rows_weekday'].max()+290),
        'validation_first_label_original':int(arrays['val_label_rows_weekday'].min()+290),'validation_last_label_original':int(arrays['val_label_rows_weekday'].max()+290),
        'validation_control_loss':old,'validation_head_loss':new,'use_head_by_prefix_validation':used,'curve':curve,
        'population_target_aux_balance':[.5,.5],'validation_target_only':True,'worker_sha256':core.sha(Path(__file__))}
    print('PREFIX_TARGET_VALIDATION',o,old,new,'USE_HEAD',used,flush=True)
    return head,report

def fitted_rollout(model,history,head,initial):
    contexts=[history[:,j].astype(np.float32).copy() for j in range(30)];chunks=[];trace={}
    for stage in range(3):
        if stage==0:h=initial['control_h_0'];base=initial['control_base_0'];scale=initial['control_scale_0']
        else:h,base,scale=core.predict128(model,contexts)
        with torch.no_grad():delta=head(torch.tensor(h,device='cuda')).cpu().numpy()*scale[:,None,None]
        value=base+delta;assert np.isfinite(value).all();chunks.append(value)
        trace.update({f'h_{stage}':h,f'base_{stage}':base,f'scale_{stage}':scale,f'context_rows_{stage}':np.array([len(c) for c in contexts])})
        if stage<2:contexts=[np.concatenate([c,value[j,:,0].astype(np.float32)]) for j,c in enumerate(contexts)]
    return np.concatenate(chunks,axis=1)[:,:289],trace

def run(model,o):
    path=HERE/'inputs'/f'{o}.npz';meta=core.read(path.with_suffix('.json'));dest=HERE/'trained'/f'{o}.npz'
    if dest.exists():raise FileExistsError(dest)
    assert core.sha(path)==meta['input_sha256'] and core.sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
    assert not meta['evaluation_future_truth_present'] and not meta['new_sunday_access'] and meta['maximum_observation_original']==o-1
    with np.load(path,allow_pickle=False) as f:history=f['history'].copy();future=f['future_timestamps'].copy()
    assert history.shape==(o-290,217) and np.isfinite(history).all()
    start=core.time.perf_counter();torch.cuda.reset_peak_memory_stats();arrays=cache(model,history,o);head,report=train_head(arrays,o)
    with np.load(HERE/'inputs'/f'{o}_target_raw.npz',allow_pickle=False) as f:old={k:f[k].copy() for k in f.files}
    with np.load(HERE/'inputs'/f'{o}_target_trace.npz',allow_pickle=False) as f:initial={k:f[k].copy() for k in f.files if k.startswith('control_')}
    if report['use_head_by_prefix_validation']:value,trace=fitted_rollout(model,history,head,initial)
    else:
        value=np.concatenate([old['control_mean'].T[...,None],old['control_quantiles'].transpose(2,1,0)],axis=-1)
        trace={k.removeprefix('control_'):v for k,v in initial.items()}
    np.savez_compressed(dest,control_mean=old['control_mean'],control_quantiles=old['control_quantiles'],
        fitted_mean=value[...,0].T,fitted_quantiles=value[...,1:].transpose(2,1,0),levels=core.LEVELS,future_timestamps=future)
    np.savez_compressed(HERE/'trained'/f'{o}_rollout_trace.npz',**{**initial,**{'fitted_'+k:v for k,v in trace.items()}})
    assert all(not p.requires_grad and p.grad is None for p in model._model.parameters())
    report.update({'origin':o,'input_sha256':core.sha(path),'output_sha256':core.sha(dest),'no_current_forecast_truth_used':True,
        'backbone_frozen':True,'frozen_core_sha256':core.sha(HERE/'frozen_core.py'),'seconds':core.time.perf_counter()-start,
        'peak_gpu_bytes':torch.cuda.max_memory_allocated()})
    core.write(dest.with_suffix('.json'),report);print('FINISHED',o,round(report['seconds'],2),flush=True)

if __name__=='__main__':
    try:core.run=run;core.main()
    except Exception as e:core.write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
