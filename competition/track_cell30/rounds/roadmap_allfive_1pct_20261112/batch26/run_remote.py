"""Direct289-step decision correction, fixed native trajectory and no feedback."""
import frozen_core as core
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
LEVELS=core.LEVELS

def median(v,w,fallback):
    total=w.sum(-1);index=(w.cumsum(-1)<total[...,None]/2).sum(-1).clip(0,v.shape[-1]-1)
    return np.where(total>1e-12,np.take_along_axis(v,index[...,None],-1)[...,0],fallback)

def queries(raw,scale,starts,time_zero):
    q=np.sort(np.maximum(raw[...,1:],0),axis=-1);center=q[...,7];mass=np.diff(np.r_[0,(LEVELS[:-1]+LEVELS[1:])/2,1])
    inv=mass/np.maximum(q,1)
    actions=np.stack([center,np.maximum(raw[...,0],0),*[median(q,inv*m,center) for m in (q>0,q>=3e5,q>=1e6)]],axis=-1).astype(np.float64)
    sigma=scale[:,None,None].astype(float);positions=np.arange(raw.shape[1]);minutes=(time_zero/60e9+5*(starts[:,None]+positions[None]))%1440
    clock=2*np.pi*minutes/1440
    extras=[np.arcsinh((q[...,10]-q[...,4])/sigma[...,0])]
    extras += [(mass*(q>=threshold)).sum(-1) for threshold in (3e5,1e6,3e6)]
    extras += [np.sin(clock),np.cos(clock),np.sin(2*clock),np.cos(2*clock),np.broadcast_to(positions[None]/288,clock.shape),np.broadcast_to(np.log1p(sigma[...,0]/1e6),clock.shape)]
    x=np.concatenate([np.arcsinh(actions/sigma),np.stack(extras,-1)],-1).astype(np.float32)
    assert x.shape==(*raw.shape[:2],15) and np.isfinite(x).all()
    return actions,x,np.maximum(actions,sigma).astype(np.float32)

class Head(nn.Module):
    def __init__(self,mean,std):
        super().__init__();self.register_buffer('h_mean',mean);self.register_buffer('h_std',std)
        self.a=nn.Linear(1280,4,bias=False);self.b=nn.Linear(19,32);self.c=nn.Linear(32,5)
        nn.init.normal_(self.a.weight,std=.02);nn.init.zeros_(self.c.weight);nn.init.zeros_(self.c.bias)
    def forward(self,h,x,scale):
        z=self.a((h-self.h_mean)/self.h_std)[:,None].expand(-1,x.shape[1],-1)
        return .15*scale*torch.tanh(self.c(torch.nn.functional.silu(self.b(torch.cat([z,x],-1)))))

def risks(pred,y,w):
    error=(pred-y[...,None])/1e6;absolute=error.abs();ys=y/1e6
    masks=[y>0,y>0,y>0,y>=3e5,y>=1e6];values=[absolute,error.square(),absolute/ys.clamp_min(1e-6)[...,None],absolute/ys.clamp_min(1e-6)[...,None],absolute/ys.clamp_min(1e-6)[...,None]]
    return torch.stack([(value*(w*mask)[...,None]).sum((0,1))/(w*mask).sum().clamp_min(1e-20) for value,mask in zip(values,masks)],-1)

def population_weights(w,cells):
    target=cells<30;counts=np.array([target.sum(),(~target).sum()]);return w*np.where(target,.5/counts[0],.5/counts[1])[:,None]

def preflight():
    rng=np.random.default_rng(1903);y=rng.uniform(1e4,4e6,(3,17));p=rng.uniform(1e4,4e6,(3,17,5));w=rng.uniform(.2,1,y.shape);w[:,14:]=0
    pt=torch.tensor(p,requires_grad=True);yt=torch.tensor(y);wt=torch.tensor(w);actual=risks(pt,yt,wt)
    error=p-y[...,None];masks=[y>0,y>0,y>0,y>=3e5,y>=1e6];values=[abs(error)/1e6,(error/1e6)**2,abs(error)/y[...,None],abs(error)/y[...,None],abs(error)/y[...,None]]
    expected=np.stack([(v*(w*m)[...,None]).sum((0,1))/(w*m).sum() for v,m in zip(values,masks)],-1)
    assert np.max(abs(actual.detach().numpy()-expected))<1e-12
    actual.sum().backward();errors=[]
    for i,j,k in ((0,1,2),(1,4,0),(2,8,4),(0,16,1)):
        eps=.1;up=p.copy();down=p.copy();up[i,j,k]+=eps;down[i,j,k]-=eps
        numerical=(risks(torch.tensor(up),yt,wt).sum()-risks(torch.tensor(down),yt,wt).sum())/(2*eps)
        errors.append(abs(float(numerical)-float(pt.grad[i,j,k])))
    assert max(errors)<1e-11 and np.count_nonzero(pt.grad.numpy()[:,14:])==0
    core.write(HERE/'preflight.json',{'risk_matrix_numpy_max_error':float(np.max(abs(actual.detach().numpy()-expected))),
        'autograd_finite_difference_max_error':max(errors),'zero_weight_unknown_horizon_gradient_zero':True})

def build_training(model,history,old,o):
    n=len(history);cuts=old['context_cuts'];cells=old['cells'];assert old['h'].shape==(6944,1280)
    chunks=[old['base']];contexts=[np.r_[history[:cut,cell].astype(np.float32),old['base'][i,:,0]] for i,(cut,cell) in enumerate(zip(cuts,cells))]
    for stage in (1,2):
        _,base,_=core.predict128(model,contexts);chunks.append(base)
        if stage==1:contexts=[np.r_[c,base[i,:,0]] for i,c in enumerate(contexts)]
    raw=np.concatenate(chunks,axis=1)[:,:289];end=n-128;multiplicity=np.zeros(n,int)
    unique=np.unique(cuts);assert len(unique)==32
    for cut in unique:multiplicity[cut:min(cut+289,end)]+=1
    y=np.zeros((len(cuts),289),np.float32);w=np.zeros_like(y);labels=np.full(y.shape,-1,np.int64)
    for i,(cut,cell) in enumerate(zip(cuts,cells)):
        length=min(289,end-cut);assert length>=128
        y[i,:length]=history[cut:cut+length,cell];w[i,:length]=1/multiplicity[cut:cut+length];labels[i,:length]=np.arange(cut,cut+length)
    assert labels[w>0].max()==end-1 and labels[w>0].min()>=128
    # Every entity-time contributes once after all overlapping cuts are weighted.
    for cell in (0,30,216):
        sums=np.bincount(labels[(cells==cell)][:][w[cells==cell]>0],weights=w[cells==cell][w[cells==cell]>0],minlength=n)
        np.testing.assert_allclose(sums[128:end],1,rtol=2e-7,atol=2e-7)
    actions,x,scale=queries(raw,old['scale'],cuts,int(old['time_zero']))
    np.savez_compressed(HERE/'trained'/f'{o}_training_actions.npz',actions=actions,target=y,weight=w,label_rows_weekday=labels,cells=cells,context_cuts=cuts)
    np.savez_compressed(HERE/'trained'/f'{o}_training_query.npz',query=x,correction_scale=scale)
    return actions,x,scale,y,w,labels

def train(old,training,arm,o):
    actions,x,scale,y,w,labels=training;torch.manual_seed(1903);rng=np.random.default_rng(1903);device='cuda'
    cells=old['cells'];target=np.flatnonzero(cells<30);aux=np.flatnonzero(cells>=30)
    h=torch.tensor(old['h'],device=device);th=h[target];ah=h[aux];mean=(th.mean(0)+ah.mean(0))/2;std=(((th-mean).square().mean(0)+(ah-mean).square().mean(0))/2).sqrt().clamp_min(.1)
    head=Head(mean,std).to(device);assert sum(p.numel() for p in head.parameters())==5925
    b=torch.tensor(actions,device=device,dtype=torch.float32);x=torch.tensor(x,device=device);scale=torch.tensor(scale,device=device);y=torch.tensor(y,device=device);w=torch.tensor(w,device=device)
    pw=torch.tensor(population_weights(w.cpu().numpy(),cells),device=device,dtype=torch.float32)
    with torch.no_grad():
        reference=risks(b,y,pw).detach().clamp_min(1e-12)
        assert torch.count_nonzero(head(h[:2],x[:2],scale[:2]))==0
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01);curve=[]
    for step in range(100):
        idx=torch.tensor(np.r_[rng.choice(target,32,False),rng.choice(aux,32,False)],device=device)
        pred=b[idx]+head(h[idx],x[idx],scale[idx]);normalized=risks(pred,y[idx],w[idx])/reference
        value=normalized.diag().mean() if arm=='role' else normalized.mean();assert torch.isfinite(value)
        opt.zero_grad(set_to_none=True);value.backward();norm=nn.utils.clip_grad_norm_(head.parameters(),1.);assert torch.isfinite(norm);opt.step()
        if step in (0,24,49,74,99):curve.append({'step':step+1,'loss':float(value.detach()),'gradient_norm_before_clip':float(norm)})
    raw=old['val_base'];va,vx,vs=queries(raw,old['val_scale'],np.full(30,int(old['val_label_rows_weekday'][0])),int(old['time_zero']))
    with torch.no_grad():
        pred=torch.tensor(va,device=device,dtype=torch.float64)+head(torch.tensor(old['val_h'],device=device),torch.tensor(vx,device=device),torch.tensor(vs,device=device)).double()
        vy=torch.tensor(old['val_target'],device=device,dtype=torch.float64);vw=torch.ones_like(vy)
        before=risks(torch.tensor(va,device=device),vy,vw).diag().cpu().numpy();after=risks(pred,vy,vw).diag().cpu().numpy()
    flags=after<=before;assert np.isfinite(after).all()
    np.savez_compressed(HERE/'trained'/f'{o}_{arm}_head.npz',**{k:v.detach().cpu().numpy() for k,v in head.state_dict().items()})
    report={'arm':arm,'steps':100,'parameters':5925,'training_max_label_original':int(labels[labels>=0].max()+290),
        'validation_first_label_original':int(old['val_label_rows_weekday'].min()+290),'validation_last_label_original':int(old['val_label_rows_weekday'].max()+290),
        'validation_control_matching_risks':before.tolist(),'validation_head_matching_risks':after.tolist(),'serve_flags':flags.tolist(),'curve':curve,
        'training_reference_matrix':reference.cpu().numpy().tolist(),'one_seed_not_independent_replicates':True,'full289_available_for_all_cases':False}
    return head,flags,report

def run(model,o):
    meta=core.read(HERE/'inputs'/f'{o}.json');assert not meta['new_sunday_access'] and not meta['evaluation_future_truth_present']
    assert core.sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
    for name,digest in meta['sources'].items():assert core.sha(HERE/'inputs'/name)==digest
    if (HERE/'trained'/f'{o}.npz').exists():raise FileExistsError(o)
    with np.load(HERE/'inputs'/f'{o}.npz',allow_pickle=False) as f:history=f['history'].copy();time_zero=int(f['timestamps'][0]);future=f['future_timestamps'].copy()
    assert history.shape==(o-290,217)
    with np.load(HERE/'inputs'/f'{o}_cache.npz',allow_pickle=False) as f:old={k:f[k].copy() for k in f.files}
    old['time_zero']=np.array(time_zero)
    for i,(cut,cell) in enumerate(zip(old['context_cuts'],old['cells'])):np.testing.assert_array_equal(old['target'][i],history[cut:cut+128,cell].astype(np.float32))
    np.testing.assert_array_equal(old['val_target'],history[-128:,:30].T.astype(np.float32))
    start=core.time.perf_counter();training=build_training(model,history,old,o)
    with np.load(HERE/'inputs'/f'{o}_raw.npz',allow_pickle=False) as f:raw=np.concatenate([f['control_mean'].T[...,None],f['control_quantiles'].transpose(2,1,0)],-1)
    with np.load(HERE/'inputs'/f'{o}_trace.npz',allow_pickle=False) as f:current_h=f['control_h_0'].copy();current_scale=f['control_scale_0'].copy()
    control,x,scale=queries(raw,current_scale,np.full(30,len(history)),time_zero);packed={'control':control.transpose(1,0,2),'future_timestamps':future};reports={}
    for arm in ('joint','role'):
        head,flags,report=train(old,training,arm,o)
        with torch.no_grad():delta=head(torch.tensor(current_h,device='cuda'),torch.tensor(x,device='cuda'),torch.tensor(scale,device='cuda')).cpu().numpy()
        fitted=control+delta*flags[None,None,:];assert np.isfinite(fitted).all();packed[arm]=fitted.transpose(1,0,2)
        report['current_gated_delta_max_abs']=np.max(abs(delta*flags),axis=(0,1)).tolist();reports[arm]=report
        print('DIRECT_HEAD',o,arm,'SERVE',flags.tolist(),flush=True)
    assert all(not p.requires_grad and p.grad is None for p in model._model.parameters())
    dest=HERE/'trained'/f'{o}.npz';np.savez_compressed(dest,**packed)
    core.write(dest.with_suffix('.json'),{'origin':o,'arms':reports,'output_sha256':core.sha(dest),'input_sha256':core.sha(HERE/'inputs'/f'{o}.npz'),
        'new_sunday_access':False,'no_current_forecast_truth_used':True,'backbone_frozen':True,'control_trajectory_not_learned_feedback':True,
        'seconds':core.time.perf_counter()-start,'script_sha256':core.sha(Path(__file__))})
    print('FINISHED_DIRECT',o,flush=True)

if __name__=='__main__':
    try:preflight();core.run=run;core.main()
    except Exception as e:core.write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
