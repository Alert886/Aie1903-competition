"""Aligned forecast fusion with change-norm budgets tied to known site scores."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from experiment import NAMES,HORIZON,metrics,sha,write
from r70_joint_guards_gpu import directions

DEV=(861,1150)
R70=np.array([127380.5978,556363.2156,580.2534,49.1858,41.3050])
V5_OFFICIAL=np.array([128799.8793,562749.5159,219.0422,49.5387,41.2184])
R8_OFFICIAL=np.array([149310.9355,623154.9704,85.7258,60.6698,46.6370])
DAMPING=.8
PROFILES={
 'strict_half':(np.zeros(5),np.array([.001,.001,.003,.002,.002]),.005),
 'balanced_half':(np.array([.002,.002,0.,.004,.004]),np.array([.004,.004,.005,.008,.008]),.005),
 'overall_one':(np.array([.01,.01,0.,.01,.01]),np.array([.015,.015,.005,.015,.015]),.01),
 'overall_two':(np.array([.02,.02,0.,.02,.02]),np.array([.025,.025,.005,.025,.025]),.02),
}

def options(members,base):
    assert members.shape==(3,289,273) and np.isfinite(members).all() and (members>=0).all()
    geo=np.exp(np.log(members.clip(1e-12)).mean(0));safe=np.maximum(geo,1.)
    pool=dict(geo_raw=geo,geo_floor1=safe,arithmetic_floor1=np.maximum(members.mean(0),1.),median_floor1=np.maximum(np.median(members,axis=0),1.))
    for cutoff in (1e3,1e4,1e5,5e5,1e6):
        gate=np.clip((cutoff-base)/(.3*cutoff),0.,1.)
        pool['low_'+str(int(cutoff))]=base+gate*(safe-base)
    cv=members.std(0)/(members.mean(0)+1.)
    consensus=1./(1.+cv**2)
    pool['consensus']=base+consensus*(safe-base)
    for threshold in (100.,1000.,10000.):
        gate=np.clip((threshold-safe)/(.7*threshold),0.,1.)*consensus
        pool['tiny_vote_'+str(int(threshold))]=base+gate*np.minimum(safe-base,0.)
    return pool

def scored(y,p,base):
    m,b=metrics(y,p),metrics(y,base);g=100*(1.-m/b)
    return dict(metrics=dict(zip(NAMES,m)),gains_pct=dict(zip(NAMES,g)),
        mean_relative_gain_pct=float(g.mean()),fixed_r70_composite=float(np.mean(m/R70)),
        fixed_r70_composite_gain_pct=float(100*(1.-np.mean(m/R70)/np.mean(b/R70))))

def solve(windows,formal,pooled_allow,window_allow,formal_fraction):
    def pack(row):
        y,p,x=row;inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
        weights=np.array([100.*inv*m/m.mean() for m in (y>0,y>=1e4,y>=1e5)])
        return y,p,x,weights,metrics(y,p)
    parts=[pack(row) for row in windows]
    pooled=pack(tuple(np.concatenate([r[i] for r in windows]) for i in range(3)))
    n=formal.shape[1];band=np.kron(np.eye(4),np.ones((1,n//4)))
    limits=formal_fraction*V5_OFFICIAL[:2]
    def risks(w,part):
        y,p,x,weights,base=part;r=p+x@w-y;e=abs(r);rms=np.sqrt(np.mean(r*r));sign=np.sign(r)
        vals=np.r_[e.mean(),rms,weights@e/len(y)]
        jac=np.vstack([sign,r/max(rms,1e-12),weights*sign])@x/len(y)
        return vals,jac,base
    def objective(w):
        values,jac,_=risks(w,pooled)
        return np.mean(values/R70)+.0005*(w@w),np.mean(jac/R70[:,None],axis=0)+.001*w
    def constraints(w):
        values,jac,b=risks(w,pooled);by=[risks(w,p) for p in parts]
        d=formal@w;rms=np.sqrt(np.mean(d*d))
        norms=np.array([abs(d).mean(),rms])
        nj=np.vstack([np.sign(d),d/max(rms,1e-12)])@formal/len(d)
        return (np.r_[1.+pooled_allow-values/b,1.-band@w,*[1.+window_allow-v/bb for v,j,bb in by],1.-norms/limits],
                np.vstack([-jac/b[:,None],-band,*[-j/bb[:,None] for v,j,bb in by],-nj/limits[:,None]]))
    r=minimize(objective,np.zeros(n),jac=True,method='SLSQP',bounds=[(0.,1.)]*n,
        constraints=[dict(type='ineq',fun=lambda w:constraints(w)[0],jac=lambda w:constraints(w)[1])],
        options=dict(maxiter=180,ftol=1e-10))
    assert np.isfinite(r.x).all()
    return r.x,dict(message=str(r.message),minimum_constraint=float(constraints(r.x)[0].min()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('data','reference','r8','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True)
    truth=pd.read_csv(a.data/'grid_train.csv').iloc[:,1:].to_numpy(float)
    ref=json.loads((a.reference/'manifest.json').read_text());audit=json.loads((a.r8/'audit.json').read_text())
    write(a.output/'plan.json',dict(development=DEV,safety_window=1439,safety_window_previously_explored=True,
        objective='mean of metrics divided by the fixed official R70 metrics',r70_official_scales=R70.tolist(),
        known_v5_official_metrics=V5_OFFICIAL.tolist(),profiles={k:(v[0].tolist(),v[1].tolist(),v[2]) for k,v in PROFILES.items()},
        damping=DAMPING,source_sha256=sha(Path(__file__)),r8_audit_sha256=sha(a.r8/'audit.json'),
        formal_prediction_use='Only known predictions and prior aggregate scores constrain changes; no hidden target values.',
        bound_conditions='V5 file identity, unchanged target set and the same pooled MAE/RMSE scorer are required. Masked metrics have no such formal guarantee.'))
    bases={};matrices={};names=None
    for o in (861,1150,1439,1728):
        path=a.reference/f'prediction_{o}.npy';assert sha(path)==ref['predictions'][str(o)]['prediction_sha256']
        bases[o]=np.load(path,allow_pickle=False)
        assert sha(a.r8/f'members_{o}.npy')==audit['origins'][str(o)]['members_sha256']
        bank=options(np.load(a.r8/f'members_{o}.npy',allow_pickle=False),bases[o])
        if names is None:names=tuple(bank)
        assert names==tuple(bank)
        matrices[o]=DAMPING*directions(bases[o],bases[o],bank)
    windows=[(truth[o:o+289].ravel(),bases[o].ravel(),matrices[o]) for o in DEV]
    y=np.concatenate([r[0] for r in windows]);b=np.concatenate([r[1] for r in windows]);rows=[]
    for profile,(pooled,window,limit) in PROFILES.items():
        w,solver=solve(windows,matrices[1728],pooled,window,limit)
        preds={o:np.maximum(bases[o]+(matrices[o]@w).reshape(289,273),0.) for o in bases}
        dev=scored(y,np.concatenate([preds[o].ravel() for o in DEV]),b)
        per=[scored(truth[o:o+289],preds[o],bases[o]) for o in DEV]
        retro=scored(truth[1439:],preds[1439],bases[1439]);g=retro['gains_pct']
        d=preds[1728]-bases[1728];norm=np.array([abs(d).mean(),np.sqrt(np.mean(d*d))])
        eligible=bool(solver['minimum_constraint']>=-1e-8 and all(r['fixed_r70_composite_gain_pct']>0 for r in per)
          and dev['fixed_r70_composite_gain_pct']>=.5 and retro['fixed_r70_composite_gain_pct']>=.5
          and min(g[k] for k in (NAMES[0],NAMES[1],NAMES[3],NAMES[4]))>=-2.
          and (norm<=limit*V5_OFFICIAL[:2]+1e-6).all())
        row=dict(profile=profile,weights=w.tolist(),solver=solver,development=dev,per_window=per,retrospective=retro,
           formal_fraction_budget=limit,formal_change_norm=norm.tolist(),
           conditional_official_mae_rmse_upper=(V5_OFFICIAL[:2]+norm).tolist(),eligible=eligible,
           worst_development_gain=min(r['fixed_r70_composite_gain_pct'] for r in per))
        rows.append(row);print(json.dumps(row,default=float),flush=True)
        np.save(a.output/f'{profile}_prediction_1439.npy',preds[1439]);np.save(a.output/f'{profile}_prediction_1728.npy',preds[1728])
    selected=max((r for r in rows if r['eligible']),key=lambda r:r['worst_development_gain'],default=None)
    write(a.output/'selection.json',dict(selected=selected,profiles=rows,options=names,validation_used_for_safety_selection=True))
    if selected:
        template=pd.read_csv(a.data/'grid_test.csv');forecast=np.load(a.output/(selected['profile']+'_prediction_1728.npy'))
        template[template.columns[1:]]=forecast;csv=a.output/'grid273_R8_V5_FUSION_V6.csv';template.to_csv(csv,index=False,float_format='%.10f')
        check=pd.read_csv(csv);assert check.shape==(289,274) and check.timestamp.equals(template.timestamp) and check.columns.equals(template.columns)
        np.testing.assert_allclose(check.iloc[:,1:],forecast,rtol=1e-14,atol=1e-8)
        write(a.output/'export.json',dict(candidate_sha256=sha(csv),profile=selected['profile']))
    # A constant blend has independent convexity bounds from both known scores.
    r8=np.load(a.r8/'prediction_1728.npy',allow_pickle=False);forecast=.92*bases[1728]+.08*r8
    t=pd.read_csv(a.data/'grid_test.csv');t[t.columns[1:]]=forecast;t.to_csv(a.output/'grid273_R8_V5_CONSTANT_08_RESEARCH.csv',index=False,float_format='%.10f')
    write(a.output/'constant_08_conditional_bounds.json',dict(weight_r8=.08,
       metric_upper_bounds=dict(zip(NAMES,.92*V5_OFFICIAL+.08*R8_OFFICIAL)),
       conditions='Both files must be the exact scored CSVs and scorer/targets unchanged. Convexity of the five pooled error metrics gives upper bounds, not predicted scores.'))
    print('SELECTED',None if selected is None else selected['profile'],flush=True)

if __name__=='__main__':main()
