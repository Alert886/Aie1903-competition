"""Separate pooled-score capacity from the unchanged original daywise gate."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
import signed_teacher as signed
from common import *
import pandas as pd
from scipy.optimize import minimize

OUT=Path(__file__).resolve().parent
t=signed.t

def main():
    path=OUT/'selection.json'
    if path.exists():raise FileExistsError(path)
    assert (OUT/'PREDECLARED.json').exists()
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    with np.load(OUT.parent/'batch05/fit_heads.npz',allow_pickle=False) as data:bank={o:data[f'{o}_native21'].copy() for o in t.FIT}
    risk=signed.SignedRisk(np.concatenate([t.truth(o,frame) for o in t.FIT]),np.concatenate([t.load_base(o) for o in t.FIT]),np.concatenate([bank[o] for o in t.FIT]))
    def beta(v):return v[:5]-v[5:10]
    def objective(v):return -v[-1]+1e-4*(beta(v)@beta(v))
    def gradient(v):return np.r_[2e-4*beta(v),-2e-4*beta(v),-1.]
    def constraint(v):return np.r_[1-v[:-1].sum(),-risk.evaluate(v[:-1])[0]-v[-1]]
    def jac(v):return np.vstack([np.r_[-np.ones(10),0.],np.c_[-risk.evaluate(v[:-1])[1],-np.ones(5)]])
    opt=minimize(objective,np.zeros(11),jac=gradient,method='SLSQP',bounds=[(0,.5)]*10+[(0,.1)],
        constraints={'type':'ineq','fun':constraint,'jac':jac},options={'maxiter':250,'ftol':1e-11})
    violation=float(max(0,-constraint(opt.x).min()));gain=keyed(-100*risk.evaluate(opt.x[:-1])[0]);success=bool(opt.success and violation<=1e-8)
    weights=beta(opt.x);result={'weights':weights.tolist(),'status':str(opt.message),'fit_success':success,'violation':violation,
        'minimum_pooled_fit_gain_pct':min(gain.values()),'pooled_fit_gain_pct':gain,
        'per_day':{str(o):keyed(100*(1-scores(t.truth(o,frame),t.load_base(o)+bank[o]@weights)/scores(t.truth(o,frame),t.load_base(o)))) for o in t.FIT},
        'diagnostic_advance':bool(success and min(gain.values())>=1.),'accepted_upgrade':False,'CSV_created':False,'official_submission':False}
    write(path,result)
    print('Pooled-protocol diagnosis:',result,flush=True)
    if result['diagnostic_advance']:
        t.OUT=OUT/'teacher_replay';late,meta=t.teachers(1439,frame,'native21');cases=truth_cases()
        base={o:t.load_base(o) for o in ORIGINS};p={o:base[o]+(late if o==1439 else bank[o])@weights for o in ORIGINS}
        write(OUT/'postfreeze.json',{'all_windows':comparison(cases,base,p),'late_teacher':meta,'accepted_upgrade':False,'CSV_created':False,'official_submission':False})

if __name__=='__main__':main()
