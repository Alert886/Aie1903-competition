"""Re-evaluate a small frozen pool and retrain three regularized residual recipes."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from round33_protocol import *
from scipy.optimize import minimize

# Fixed BEFORE running this study. No full six-fold scan or winner search.
RECIPES=[dict(name='expert_residual',features='experts',reg=.1,cap=.1),
         dict(name='level_residual',features='level',reg=.1,cap=.1),
         dict(name='state_residual',features='state',reg=.1,cap=.1)]

def frozen_pool():
    pool={'early_rebuilt':anchor(),'anti_overfit':anti()}
    for name,folder in [
        ('round11',ROOT.parent/'round11_cell30_20261102/selected'),
        ('round30',ROOT.parent/'round30_cell30_dual_20261103/decisions/timesfm_log_mae0.25_mix0.25')]:
        pool[name]={o:np.load(folder/f'prediction_{o}.npy') for o in ALL}
    for name in ['asinh64_equal','log64_equal']:
        for step in [200,400]:
            folder=ROOT.parent/f'round30_cell30_dual_20261103/neural/{name}'
            preds={o:np.mean([np.load(folder/f's{s}/{o}/prediction{step}.npy') for s in [42,1903]],axis=0) for o in ALL}
            pool[f'lstm_{name}_{step}_mix025']={o:.75*pool['early_rebuilt'][o]+.25*preds[o] for o in ALL}
    return pool

def experts():
    result={}
    for o in ALL:
        with np.load(ROOT.parent/f'round25_cell30_20261103/prepared/{o}.npz') as z:
            result[o]=z['p'].copy()
    return result

def design(prefix,o,b,p,kind):
    assert len(prefix)==o
    prefix=np.ascontiguousarray(prefix)
    # Scale only from each forecast's visible prefix. Raw-unit losses below preserve high-flow costs.
    scale=np.maximum(prefix.mean(0),1.)
    relative=np.log1p(b/scale)
    features=[np.ones_like(b),relative,np.clip(relative-1,0,None)]
    if kind in ['experts','state']:
        features=[np.clip((p[...,j]-b)/scale,-2,2) for j in range(p.shape[-1])]
    if kind=='state':
        drift=np.log((prefix[-24:].mean(0)+1)/(prefix[-312:-288].mean(0)+1)).clip(-1,1)
        volatility=np.log((prefix[-72:].std(0)+1)/(prefix[-360:-288].std(0)+1)).clip(-1,1)
        decay=np.exp(-np.arange(H)/72)[:,None]
        features += [np.ones_like(b),relative, np.broadcast_to(drift,b.shape)*decay,
            np.broadcast_to(volatility,b.shape),np.broadcast_to(drift,b.shape)*relative]
    return np.stack(features,-1)*scale[None,:,None]/1e6

def fit_predict(y,o,reference,ex,cfg):
    mature=mature_origins(o)
    if not mature:
        return reference[o].copy(),dict(origin=o,training_origins=[],fallback=True)
    assert_separate(mature,[o])
    x=np.concatenate([design(y[:s],s,reference[s],ex[s],cfg['features']).reshape(-1,design_dim(cfg,ex[s])) for s in mature])
    yy=np.concatenate([y[s:s+H].ravel() for s in mature])/1e6
    bb=np.concatenate([reference[s].ravel() for s in mature])/1e6
    scale=np.array([np.mean(abs(bb-yy)),np.sqrt(np.mean((bb-yy)**2))]).clip(1e-8)
    cap=cfg['cap']*np.maximum(bb,1e-6)
    def objective(theta):
        raw=x@theta;correction=np.clip(raw,-cap,cap);err=bb+correction-yy
        smooth=np.sqrt(err*err+(.01*scale[0])**2);rms=np.sqrt(np.mean(err*err)+1e-16)
        loss=.5*(smooth.mean()/scale[0]+rms/scale[1])+cfg['reg']*np.dot(theta,theta)
        derivative=.5*(err/smooth/scale[0]+err/(rms*scale[1]))/len(yy)
        derivative*= (abs(raw)<cap)
        return loss,x.T@derivative+2*cfg['reg']*theta
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',bounds=[(-.25,.25)]*x.shape[1],options={'maxiter':100,'ftol':1e-10})
    accepted=bool(opt.success and np.isfinite(opt.x).all() and objective(opt.x)[0]<=objective(np.zeros(x.shape[1]))[0])
    theta=opt.x if accepted else np.zeros(x.shape[1])
    xx=design(y[:o],o,reference[o],ex[o],cfg['features'])
    delta=np.clip((xx@theta)*1e6,-cfg['cap']*reference[o],cfg['cap']*reference[o])
    pred=np.maximum(0,reference[o]+delta)
    return pred,dict(origin=o,training_origins=mature,last_label=max(mature)+H-1,
        theta=theta.tolist(),accepted_fit=accepted,solver_success=bool(opt.success),message=str(opt.message),
        objective=float(objective(theta)[0]),fallback=not accepted)

def design_dim(cfg,ex): return 3 if cfg['features']=='level' else ex.shape[-1]+(5 if cfg['features']=='state' else 0)

def main():
    pool=frozen_pool(); y,_,test=data();base=pool['early_rebuilt'];ex=experts()
    register(dict(frozen=list(pool),new_recipes=RECIPES,selector_min_windows=2))
    records=[]
    for cfg in RECIPES:
        preds={};model_rows=[]
        for o in ALL:
            preds[o],rec=fit_predict(y,o,base,ex,cfg)
            model_rows.append(rec)
            folder=OUT/'candidates'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
            np.save(folder/f'prediction_{o}.npy',preds[o]);write(folder/f'model_{o}.json',rec)
        pool[cfg['name']]=preds
        records.append(dict(config=cfg,models=model_rows))
        print('FITTED',cfg['name'],flush=True)
    chosen={};selections=[]
    for o in ALL:
        name,record=select(o,y,pool,base)
        chosen[o]=pool[name][o];selections.append(record)
        folder=OUT/'forward_selected';folder.mkdir(exist_ok=True)
        np.save(folder/f'prediction_{o}.npy',chosen[o])
    # All individual rows are descriptive. Only the predeclared forward selector is the main system.
    rows=[]
    for name,ps in list(pool.items())+[('forward_selected',chosen)]:
        rows.append(dict(name=name,vs_fixed_primary=evaluate(y,ps,base),vs_anti=evaluate(y,ps,pool['anti_overfit']),
            evaluation_role='primary_forward_policy' if name=='forward_selected' else 'exploratory_do_not_promote_from_outer_scores'))
    result=dict(fits=records,selections=selections,rows=rows,automatic_submission=False,
        qualification=next(r for r in rows if r['name']=='forward_selected'),
        limits=['Inherited experts previously selected on these labels; full-pipeline independence is NOT restored.',
                'Three nonoverlapping outer windows, all previously exposed. No fresh holdout or official claim.',
                'Early primary is reconstructed, not exact lost original weights.'])
    write(OUT/'results.json',result)
    write(OUT/'environment.json',dict(python=__import__('sys').version,numpy=np.__version__,pandas=pd.__version__,
        scipy=__import__('scipy').__version__,source={n:sha(ROOT/n) for n in ['round33_protocol.py','round33_reassess.py']}))
    for r in rows:
        g=r['vs_fixed_primary']['pooled_gains'];a=r['vs_anti']['pooled_gains']
        print(r['name'],dict(primary={k:round(g[k],6) for k in METRICS[:2]},anti={k:round(a[k],6) for k in METRICS[:2]}),flush=True)
    print('SELECTED',[(r['origin'],r['selected']) for r in selections],flush=True)

if __name__=='__main__': main()
