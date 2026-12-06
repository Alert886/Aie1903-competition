"""One controlled sign ablation for newly trained Substantial risk teachers."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch05'))
import train_risk as t
from common import *
import pandas as pd
from scipy.optimize import minimize

OUT=Path(__file__).resolve().parent

class SignedRisk(t.Risk):
    def __init__(self,y,p,d):
        super().__init__(y,p,d)
        self.d=np.concatenate([self.d,-self.d],axis=1)

def fit(frame,bank):
    risks=[SignedRisk(t.truth(o,frame),t.load_base(o),bank[o]) for o in t.FIT]
    def beta(v):return v[:5]-v[5:10]
    def objective(v):return -v[-1]+1e-4*(beta(v)@beta(v))
    def gradient(v):return np.r_[2e-4*beta(v),-2e-4*beta(v),-1.]
    def constraints(v):return np.r_[1-v[:-1].sum(),*[-r.evaluate(v[:-1])[0]-v[-1] for r in risks]]
    def jac(v):return np.vstack([np.r_[-np.ones(10),0.],*[np.c_[-r.evaluate(v[:-1])[1],-np.ones(5)] for r in risks]])
    opt=minimize(objective,np.zeros(11),jac=gradient,method='SLSQP',bounds=[(0,.5)]*10+[(0,.1)],
                 constraints={'type':'ineq','fun':constraints,'jac':jac},options={'maxiter':250,'ftol':1e-11})
    violation=float(max(0,-constraints(opt.x).min()));minimum=100*min(-r.evaluate(opt.x[:-1])[0].max() for r in risks)
    return {'signed_weights':beta(opt.x).tolist(),'split_weights':opt.x[:-1].tolist(),'success':bool(opt.success and violation<=1e-8),
        'status':str(opt.message),'iterations':int(opt.nit),'violation':violation,'min_fit_gain_pct':float(minimum),
        'fit_gains_pct':{str(o):keyed(-100*r.evaluate(opt.x[:-1])[0]) for o,r in zip(t.FIT,risks)}}

def main():
    path=OUT/'selection.json'
    if path.exists():raise FileExistsError(path)
    assert (OUT/'PREDECLARED.json').exists()
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    banks={};arms={}
    with np.load(OUT.parent/'batch05/fit_heads.npz',allow_pickle=False) as bank:
        for arm in ('matched','native21'):banks[arm]={o:bank[f'{o}_{arm}'].copy() for o in t.FIT}
    for arm in banks:
        arms[arm]=fit(frame,banks[arm]);print('SIGNED FIT',arm,arms[arm],flush=True)
    eligible=[a for a,v in arms.items() if v['success'] and v['min_fit_gain_pct']>=.1]
    chosen=None
    if 'native21' in eligible and arms['native21']['min_fit_gain_pct']>=arms['matched']['min_fit_gain_pct']+.01:chosen='native21'
    elif 'matched' in eligible:chosen='matched'
    selection={'arms':arms,'chosen_before1439':chosen,'selection_frozen':True,'official_submission':False}
    write(path,selection)
    if chosen is None:
        write(OUT/'results.json',{'selection':selection,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
        print('No eligible FIT arm; stop before1439.',flush=True);return
    # Reuse unchanged teacher implementation but keep new job artifacts outside frozen batch05.
    t.OUT=OUT/'teacher_replay'
    banklate,meta=t.teachers(1439,frame,chosen)
    weights=np.array(arms[chosen]['signed_weights']);cases=truth_cases();preds={};baseline={};packed={}
    for o in ORIGINS:
        d=banklate if o==1439 else banks[chosen][o]
        baseline[o]=t.load_base(o);preds[o]=baseline[o]+d@weights
        assert np.isfinite(preds[o]).all() and (preds[o]>=0).all()
        packed[f'{o}_candidate']=preds[o]
    shift={o:preds[o]-baseline[o] for o in ORIGINS}
    transfer={n:comparison(cases,p,{o:np.maximum(p[o]+shift[o],1.) for o in ORIGINS}) for n,p in {
        'R65':{o:prediction('round65_cell30_seven_family_grand_pareto_20261104',o,'causal_selected') for o in ORIGINS},
        'R81':{o:prediction('round81_cell30_eight_phase_harmonic_bayes_20261104',o,'c30_r81_eight_phase_ultra_mae_rmse') for o in ORIGINS}}.items()}
    own=comparison(cases,baseline,preds)
    result={'selection':selection,'late_teacher':meta,'late1439_built_or_scored':True,'own_parent':own,'predeclared_transfer':transfer,
            'accepted_upgrade':False,'official_submission':False,'performance_gate_pass':bool(own['original_per_window_001pct_gate']
                and all(min(r['pooled']['gain_pct'].values())>=-1e-10
                    and all(min(w['gain_pct'].values())>=-1e-10 for w in r['windows'].values()) for r in transfer.values()))}
    write(OUT/'results.json',result);np.savez_compressed(OUT/'predictions.npz',**packed)
    print('Postfreeze pooled:',own['pooled']['gain_pct'],flush=True)
    print('Postfreeze1439:',own['windows']['1439']['gain_pct'],flush=True)

if __name__=='__main__':main()
