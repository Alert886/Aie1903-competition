"""Regularized Cell-specific regression in forecast space, with known children."""
import sys,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
import signed_teacher as prior
from common import *
import pandas as pd
from scipy.optimize import minimize

OUT=Path(__file__).resolve().parent

def loss(beta,x,target,weight,kind,epsilon):
    e=x@beta-target
    if kind=='rmse':values=.5*e*e;derivative=e
    else:
        values=np.sqrt(e*e+epsilon*epsilon);derivative=e/values
    return float(np.mean(weight*values)+.05*(beta@beta)),x.T@(weight*derivative)/len(e)+.1*beta

def hessian(beta,x,target,weight,kind,epsilon):
    e=x@beta-target
    curvature=np.ones(len(e)) if kind=='rmse' else epsilon**2/(e*e+epsilon**2)**1.5
    return x.T@((weight*curvature)[:,None]*x)/len(e)+.1*np.eye(x.shape[1])

def preflight():
    rng=np.random.default_rng(1903);x=rng.normal(size=(31,12));x[:,0]=1;target=rng.normal(size=31);weight=rng.uniform(.1,2,size=31);weight/=weight.mean();beta=rng.normal(size=12)*.1
    checks={}
    for kind in ('rmse','absolute'):
        value,g=loss(beta,x,target,weight,kind,.02);errors=[]
        for j in range(12):
            step=np.zeros(12);step[j]=1e-6
            numerical=(loss(beta+step,x,target,weight,kind,.02)[0]-loss(beta-step,x,target,weight,kind,.02)[0])/2e-6
            errors.append(abs(numerical-g[j]))
        exact=hessian(beta,x,target,weight,kind,.02);columns=[]
        for j in range(12):
            step=np.zeros(12);step[j]=1e-6
            columns.append((loss(beta+step,x,target,weight,kind,.02)[1]-loss(beta-step,x,target,weight,kind,.02)[1])/2e-6)
        herror=float(np.max(abs(np.stack(columns,axis=1)-exact)))
        assert max(errors)<1e-7 and herror<1e-6
        checks[kind]={'max_finite_difference_gradient_error':max(errors),'max_finite_difference_full_hessian_error':herror}
    write(OUT/'preflight.json',checks)

def matrix(o,grid,ids,arm):
    p=prior.t.load_base(o);x=np.zeros((289,30,12));x[...,0]=1;x[...,1]=p
    if arm=='own_plus_children':
        g=np.load(grid.GRID/f'rebuilt/predictions/{o}/grand_pareto_5m.npy',allow_pickle=False)
        assert g.shape==(289,273) and np.isfinite(g).all() and g.min()>=0
        for j,index in enumerate(ids):
            assert len(index)<=10;x[:,j,2:2+len(index)]=g[:,index]
    return x

def teachers(o,frame,grid,ids,arm):
    groups=grid.visible.visible_rows(o);xx=[];ys=[];ps=[]
    for s,rows in groups.items():
        assert s+max(rows)<o
        xx.append(matrix(s,grid,ids,arm)[rows]);ys.append(prior.t.truth(s,frame)[rows]);ps.append(prior.t.load_base(s)[rows])
    raw=np.concatenate(xx);y=np.concatenate(ys);p=np.concatenate(ps);query=matrix(o,grid,ids,arm);base=prior.t.load_base(o)
    cache=OUT/'trained'/arm/f'{o}.json';cached=read(cache) if cache.exists() else None
    if cached is not None:assert cached['origin']==o and cached['arm']==arm and cached['training_time_rows']==len(y)
    result=np.zeros((289,30,5));records=[]
    for j in range(30):
        center=raw[:,j,1:].mean(0);spread=np.maximum(raw[:,j,1:].std(0),1.)
        x=np.c_[np.ones(len(y)),(raw[:,j,1:]-center)/spread];q=np.c_[np.ones(289),(query[:,j,1:]-center)/spread]
        scale=float(p[:,j].mean());target=(y[:,j]-p[:,j])/scale;epsilon=float(.01*np.median(y[:,j])/scale)
        if cached is not None:
            old=cached['cells'][j]
            np.testing.assert_array_equal(center,np.array(old['input_center']));np.testing.assert_array_equal(spread,np.array(old['input_std']))
            assert scale==old['target_scale'] and epsilon==old['epsilon']
        weights=[np.ones(len(y)),np.ones(len(y)),1/y[:,j],(y[:,j]>=3e5)/y[:,j],(y[:,j]>=1e6)/y[:,j]]
        models=[]
        for k,w in enumerate(weights):
            keep=w>0
            if keep.sum()<20:
                models.append({'skipped_insufficient_supported_rows':True,'count':int(keep.sum())});continue
            weight=w[keep]/w[keep].mean();kind='rmse' if k==1 else 'absolute'
            objective=lambda beta:loss(beta,x[keep],target[keep],weight,kind,epsilon)
            if cached is not None:
                record=old['models'][k];beta=np.array(record['coefficients']);gradient=float(np.max(abs(objective(beta)[1])))
                assert record['optimizer_success'] and np.isfinite(beta).all() and gradient<=1e-5
            else:
                fit=minimize(objective,np.zeros(12),method='L-BFGS-B',jac=True,options={'maxiter':250,'gtol':1e-7,'ftol':1e-12})
                beta=fit.x.copy();gradient=float(np.max(abs(objective(beta)[1])));before=gradient;polish=0
                if fit.success and gradient>1e-5:
                    assert (OUT/'NUMERICAL_REPAIR.json').exists()
                    candidate=beta-np.linalg.solve(hessian(beta,x[keep],target[keep],weight,kind,epsilon),objective(beta)[1])
                    assert objective(candidate)[0]<=objective(beta)[0]+1e-12
                    beta=candidate;gradient=float(np.max(abs(objective(beta)[1])));polish=1
                assert fit.success and np.isfinite(beta).all() and gradient<=1e-5,(o,arm,j,k,fit.message,gradient)
                record={'coefficients':beta.tolist(),'optimizer_success':bool(fit.success),'iterations':int(fit.nit),
                    'maximum_abs_gradient':gradient,'gradient_before_polish':before,'one_newton_polish_steps':polish,
                    'training_rows':int(keep.sum()),'objective':kind}
            result[:,j,k]=np.clip((q@beta)*scale,-.15*base[:,j],.15*base[:,j]);models.append(record)
        records.append({'cell_index':j,'input_center':center.tolist(),'input_std':spread.tolist(),'target_scale':scale,'epsilon':epsilon,'models':models})
    folder=OUT/'trained'/arm;folder.mkdir(parents=True,exist_ok=True)
    metadata={'origin':o,'arm':arm,'max_training_label':max(s+max(r) for s,r in groups.items()),'training_time_rows':len(y),
        'actual_source_origins':list(groups),'no_new_sunday_access':True,'no_grid_truth_read':True,'legacy_forecasts_inherited':True,'cells':records}
    if cached is None:write(folder/f'{o}.json',metadata)
    return result,{'origin':o,'training_time_rows':len(y),'max_training_label':metadata['max_training_label'],
        'fitted_models':sum(not m.get('skipped_insufficient_supported_rows',False) for c in records for m in c['models'])}

def main():
    dest=OUT/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert (OUT/'PREDECLARED.json').exists();preflight()
    spec=importlib.util.spec_from_file_location('cell_mapping_grid',OUT.parent/'batch16/run.py');grid=importlib.util.module_from_spec(spec);spec.loader.exec_module(grid)
    source=grid.ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert grid.sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    ids,first,receipt=grid.mapping(frame)
    for o in (336,625,861,1150):assert pd.Timestamp(frame.index[o-290])==first+pd.Timedelta(minutes=o*5)
    write(OUT/'input_receipt.json',receipt)
    bank={'own_only':{},'own_plus_children':{}};metadata={};saved={}
    for arm in bank:
        metadata[arm]={}
        for o in (861,1150):
            bank[arm][o],metadata[arm][str(o)]=teachers(o,frame,grid,ids,arm);saved[f'{o}_{arm}']=bank[arm][o]
        print('Completed Cell-specific forecast mapping',arm,flush=True)
    fit={name:prior.fit(frame,d) for name,d in bank.items()};increment=fit['own_plus_children']['min_fit_gain_pct']-fit['own_only']['min_fit_gain_pct']
    eligible=[name for name,j in fit.items() if j['success'] and j['min_fit_gain_pct']>=.1 and (name=='own_only' or increment>=.01)]
    chosen=max(eligible,key=lambda name:fit[name]['min_fit_gain_pct'],default=None)
    write(dest,{'arms':fit,'children_increment_pp':increment,'chosen_before1439':chosen,'selection_frozen':True,
        'training':metadata,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'fit_heads.npz',**saved)
    print({name:{'minFIT_gain_pct':v['min_fit_gain_pct'],'fit_success':v['success']} for name,v in fit.items()},flush=True)
    if chosen is None:return
    late,late_meta=teachers(1439,frame,grid,ids,chosen);weights=np.array(fit[chosen]['signed_weights']);base={o:prior.t.load_base(o) for o in ORIGINS}
    delta={o:(late if o==1439 else bank[chosen][o])@weights for o in ORIGINS};cases=truth_cases()
    own=comparison(cases,base,{o:base[o]+delta[o] for o in ORIGINS});transfers={}
    for name,directory,key in [('R65','round65_cell30_seven_family_grand_pareto_20261104','causal_selected'),
            ('R81','round81_cell30_eight_phase_harmonic_bayes_20261104','c30_r81_eight_phase_ultra_mae_rmse')]:
        parent={o:prediction(directory,o,key) for o in ORIGINS}
        transfers[name]=comparison(cases,parent,{o:np.maximum(parent[o]+delta[o],1.) for o in ORIGINS})
    gate=bool(own['original_per_window_001pct_gate'] and min(own['pooled']['gain_pct'].values())>0 and
        all(min(r['pooled']['gain_pct'].values())>=-1e-10 and all(min(v['gain_pct'].values())>=-1e-10 for v in r['windows'].values()) for r in transfers.values()))
    write(OUT/'results.json',{'chosen':chosen,'late_teacher':late_meta,'own_parent':own,'transfers':transfers,
        'performance_gate_pass':gate,'late1439_built_or_scored':True,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'predictions.npz',**{str(o):base[o]+delta[o] for o in ORIGINS})
    print('Postfreeze',own['windows']['1439']['gain_pct'],'qualified',gate,flush=True)

if __name__=='__main__':main()
