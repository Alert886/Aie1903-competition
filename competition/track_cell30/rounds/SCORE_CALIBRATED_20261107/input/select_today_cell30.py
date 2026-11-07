"""Group-aware/smoothed backbone innovations for limited Cell30 portal trials."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

OFFICIAL=np.array([422788.8227,865397.0187,34.8691,30.4317,25.5266])
NAMES=('MAE','RMSE','MAPE','MAPE_ge_300000','MAPE_ge_1000000')
ORIGINS=(861,1150,1439,1728);H=289
LEVELS=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])
MASS=np.diff(np.r_[0,(LEVELS[:-1]+LEVELS[1:])/2,1])
PROFILES={'guarded':(np.array([.005,.005,0,.01,.01]),np.full(5,.02),.03),
          'balanced':(np.array([.015,.015,0,.02,.02]),np.full(5,.03),.05)}
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def metrics(y,p):
    e=abs(y-p)
    return np.r_[e.mean(),np.sqrt(np.mean(e*e)),[100*np.mean(e[m]/y[m]) for m in (y>0,y>=3e5,y>=1e6)]]
def score(y,p,b):
    m,r=metrics(y,p),metrics(y,b)
    return dict(metrics=dict(zip(NAMES,m)),changes_pct=dict(zip(NAMES,100*(m/r-1))),
        mean_relative_gain_pct=float(100*np.mean(1-m/r)),
        fixed_frozen_gain_pct=float(100*(1-np.mean(m/OFFICIAL)/np.mean(r/OFFICIAL))))

def pool(study,origin,base):
    result={};sources={}
    specs=(('raw48',300,'median'),('raw144',300,'median'),('raw144',100,'mean'),
        ('log48',300,'mean'),('log48',100,'mean'),('full',150,'median'),
        ('full',50,'median'),('full',150,'mean'))
    for name,step,kind in specs:
        folder=study/(f'calendar_full_training/{origin}/raw48' if name=='full' else f'calendar_lora_training/{origin}/{name}')
        record=json.loads((folder/'complete.json').read_text())
        assert record['max_training_label']==origin-1
        assert record['prepared_future_equal'] and record['reloaded_future_forecast_equal']
        assert sha(folder/'frozen.npy')==record['frozen_sha256']
        path=folder/f'quantiles{step}.npy';assert sha(path)==record['checkpoints'][str(step)]['prediction_sha256']
        q=np.load(path,allow_pickle=False);f=np.load(folder/'frozen.npy',allow_pickle=False)
        sources[f'{name}_{step}']=dict(record_sha256=sha(folder/'complete.json'),prediction_sha256=sha(path))
        new,old=(q[10],f[10]) if kind=='median' else (np.sum(q*MASS[:,None,None],axis=0),np.sum(f*MASS[:,None,None],axis=0))
        for transform,delta in (('absolute',new-old),('relative',base*(new/np.maximum(old,1)-1))):
            delta=np.clip(delta,-.2*base,.2*base)
            for sigma in (0,12):
                adjusted=delta if sigma==0 else gaussian_filter1d(delta,sigma,axis=0,mode='nearest')
                result[f'{name}_{step}_{kind}_{transform}_smooth{sigma}']=base+np.clip(adjusted,-.2*base,.2*base)
    return result,sources

def grouping(truth):
    # A shared prefix fixed before every evaluated forecast; five groups of six.
    sun=truth[2:290].mean(0);mon=truth[290:576].mean(0)
    ratio=(sun+100)/(mon+100)
    order=np.argsort(ratio,kind='stable');group=np.empty(30,dtype=int)
    group[order]=np.arange(30)//6
    return group,dict(prefix_end_exclusive=576,weekend_weekday_ratios=ratio.tolist(),groups=group.tolist(),
        prefix_numeric_sha256=hashlib.sha256(truth[:576].tobytes()).hexdigest())

def matrix(base,proposals,scheme,groups):
    if scheme=='flow':
        log=np.log10(base);t=[np.clip((log-lo)/w,0,1) for lo,w in ((5.4,.4),(5.8,.3),(6.15,.3))]
        bands=(1-t[0],t[0]-t[1],t[1]-t[2],t[2])
    else:bands=[np.broadcast_to((groups==g)[None],base.shape) for g in range(5)]
    return np.column_stack([((p-base)*b).ravel() for b in bands for p in proposals.values()]),len(bands)

def solve(parts,formal,groups,allow,per_allow,fraction,shrink):
    def pack(row):
        y,p,x=row;inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
        weighted=np.array([100*inv*m/m.mean() for m in (y>0,y>=3e5,y>=1e6)])
        return y,p,x,weighted,metrics(y,p)
    separate=[pack(row) for row in parts];pooled=pack(tuple(np.concatenate([r[i] for r in parts]) for i in range(3)))
    columns=formal.shape[1];count=columns//groups;band=np.kron(np.eye(groups),np.ones((1,count)))
    limits=fraction*OFFICIAL[:2]
    def risks(w,row):
        y,p,x,weight,baseline=row;r=p+x@w-y;ae=abs(r);rmse=np.sqrt(np.mean(r*r));sign=np.sign(r)
        values=np.r_[ae.mean(),rmse,weight@ae/len(y)]
        jac=np.vstack([sign,r/max(rmse,1e-12),weight*sign])@x/len(y)
        return values,jac,baseline
    def objective(w):
        value,jac,_=risks(w,pooled);ww=w.reshape(groups,count);difference=ww-ww.mean(0)
        regularization=shrink*np.sum(difference**2)+.0005*(w@w)
        grad=2*shrink*difference.ravel()+.001*w
        return np.mean(value/OFFICIAL)+regularization,np.mean(jac/OFFICIAL[:,None],axis=0)+grad
    def constraint(w):
        value,jac,b=risks(w,pooled);others=[risks(w,s) for s in separate]
        d=formal@w;rms=np.sqrt(np.mean(d*d));norm=np.array([abs(d).mean(),rms])
        derivative=np.vstack([np.sign(d),d/max(rms,1e-12)])@formal/len(d)
        return np.r_[1+allow-value/b,1-band@w,*[1+per_allow-v/bb for v,j,bb in others],1-norm/limits],\
            np.vstack([-jac/b[:,None],-band,*[-j/bb[:,None] for v,j,bb in others],-derivative/limits[:,None]])
    result=minimize(objective,np.zeros(columns),jac=True,method='SLSQP',bounds=[(0.,1.)]*columns,
        constraints=[dict(type='ineq',fun=lambda w:constraint(w)[0],jac=lambda w:constraint(w)[1])],
        options=dict(maxiter=120,ftol=1e-10))
    return result.x,dict(success=bool(result.success),message=str(result.message),minimum_constraint=float(constraint(result.x)[0].min()))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    truth=pd.read_csv(a.study/'frozen_bundle/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    assert sha(a.study/'frozen_bundle/CELL30_FROZEN_OVERALL_RESEARCH.csv')=='d5fa6644b763cae0163774a8d4ed7de9bbbef7f023ba4d7b8120873db4ae32cb'
    groups,audit=grouping(truth);bases={};proposals={};sources={}
    ref=json.loads((a.study/'frozen_reference/manifest.json').read_text())
    for o in ORIGINS:
        path=a.study/f'frozen_reference/prediction_{o}.npy';assert sha(path)==ref['prediction_hashes'][str(o)]
        bases[o]=np.load(path);proposals[o],sources[str(o)]=pool(a.study,o,bases[o])
        np.savez_compressed(a.output/f'options_{o}.npz',**proposals[o])
    names=list(proposals[861]);assert all(names==list(p) for p in proposals.values())
    write(a.output/'plan.json',dict(source_sha256=sha(Path(__file__)),groups=audit,options=names,sources=sources,
        development=[861,1150],retrospective=1439,formal=1728,all_history_previously_explored=True,
        purpose='Prepare a portal exploration after the user allocated two Cell30 submissions. Prior unsuccessful research stays unchanged.',
        old_upgrade_gate='Development and retrospective fixed composite gain both >=0.5%.',
        exploration_gate='Both development windows positive, retrospective composite gain >=0.1%, retrospective each metric regression <=2%, formal norms within budget.',
        primary_ranking='Prefer old-gate qualified candidates, then maximize worst of all three historical composite gains.',
        teacher_shortlist='Median/mean branches shortlisted using the prior development-only weights; this reuses explored development data.',
        fixed_scales=OFFICIAL.tolist(),official_result=None))
    y=np.concatenate([truth[o:o+H] for o in (861,1150)]);b=np.concatenate([bases[o] for o in (861,1150)]);rows=[]
    for scheme in ('flow','profile_groups'):
        matrices={o:matrix(bases[o],proposals[o],scheme,groups)[0] for o in ORIGINS}
        count=4 if scheme=='flow' else 5
        parts=[(truth[o:o+H].ravel(),bases[o].ravel(),matrices[o]) for o in (861,1150)]
        for shrink in (.002,.02):
            for profile,(allow,per_allow,budget) in PROFILES.items():
                label=f'{scheme}_shrink{shrink}_{profile}';weights,solver=solve(parts,matrices[1728],count,allow,per_allow,budget,shrink)
                forecasts={o:np.maximum(bases[o]+(matrices[o]@weights).reshape(H,30),0) for o in ORIGINS}
                dev=score(y,np.concatenate([forecasts[o] for o in (861,1150)]),b)
                per=[score(truth[o:o+H],forecasts[o],bases[o]) for o in (861,1150)]
                retro=score(truth[1439:],forecasts[1439],bases[1439]);d=forecasts[1728]-bases[1728]
                norms=np.array([abs(d).mean(),np.sqrt(np.mean(d*d))])
                feasible=bool(solver['minimum_constraint']>=-1e-8 and (norms<=budget*OFFICIAL[:2]+1e-6).all())
                exploratory=bool(feasible and min(r['fixed_frozen_gain_pct'] for r in per)>0 and retro['fixed_frozen_gain_pct']>=.1 and max(retro['changes_pct'].values())<=2.)
                primary=bool(exploratory and min(dev['fixed_frozen_gain_pct'],retro['fixed_frozen_gain_pct'])>=.5)
                worst=min(r['fixed_frozen_gain_pct'] for r in per+[retro])
                row=dict(label=label,scheme=scheme,groups_count=count,weights=weights.tolist(),solver=solver,
                    development=dev,per_development_window=per,retrospective=retro,formal_change_norm=norms.tolist(),
                    conditional_official_mae_rmse_upper=(OFFICIAL[:2]+norms).tolist(),budget_fraction=budget,
                    primary_qualified=primary,exploration_eligible=exploratory,worst_window_composite_gain_pct=worst)
                rows.append(row)
                for o in ORIGINS:np.save(a.output/f'{label}_prediction_{o}.npy',forecasts[o])
                print(json.dumps(dict(label=label,dev_gain=dev['fixed_frozen_gain_pct'],retro_gain=retro['fixed_frozen_gain_pct'],
                    worst_gain=worst,primary=primary,exploratory=exploratory)),flush=True)
    selected=max((r for r in rows if r['exploration_eligible']),key=lambda r:(r['primary_qualified'],r['worst_window_composite_gain_pct']),default=None)
    write(a.output/'selection.json',dict(selected=selected,profiles=rows,options=names,official_result=None))
    if selected:
        frame=pd.read_csv(a.study/'frozen_bundle/cell_30_test.csv');pred=np.load(a.output/f'{selected["label"]}_prediction_1728.npy')
        frame[frame.columns[1:]]=pred;csv=a.output/'CELL30_TODAY_BALANCED_TRIAL.csv';frame.to_csv(csv,index=False,float_format='%.10f')
        check=pd.read_csv(csv);assert check.shape==(289,31) and check.timestamp.equals(frame.timestamp) and check.columns.equals(frame.columns)
        np.testing.assert_allclose(check.iloc[:,1:],pred,rtol=1e-14,atol=1e-8)
        write(a.output/'export.json',dict(candidate_sha256=sha(csv),primary_qualified=selected['primary_qualified'],official_result=None))
    print('SELECTED',None if selected is None else selected['label'],flush=True)
if __name__=='__main__':main()
