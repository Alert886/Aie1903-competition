"""Predictive expected-risk projection; true metrics remain the acceptance test."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch05'))
import train_risk as t
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent
PARENTS={'R65':('round65_cell30_seven_family_grand_pareto_20261104','causal_selected'),
    'R81':('round81_cell30_eight_phase_harmonic_bayes_20261104','c30_r81_eight_phase_ultra_mae_rmse')}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class Projection:
    def __init__(self,p,delta,q,mass):
        self.p=p;self.delta=delta;self.q=q
        # axes: posterior assumption, support, time, Cell.
        self.weights=[mass,mass/np.maximum(q,1)*(q>0),mass/np.maximum(q,1)*(q>=3e5),mass/np.maximum(q,1)*(q>=1e6)]
        self.old=abs(p[None,None]-q);self.total=np.sum(mass,axis=1);self.mean_sum=np.sum(mass*q,axis=1)

    def differences(self,alpha):
        d=alpha*self.delta
        change=abs((self.p+d)[None,None]-self.q)-self.old
        absolute=[np.sum(w*change,axis=1) for w in self.weights]
        square=self.total*d[None]**2+2*d[None]*(self.total*self.p[None]-self.mean_sum)
        return [absolute[0],square,*absolute[1:]]

    def feasible(self,alpha):
        return np.logical_and.reduce([np.all(x<=0,axis=0) for x in self.differences(alpha)])

    def run(self):
        full=self.feasible(np.ones_like(self.p));lo=full.astype(float);hi=np.ones_like(lo)
        for _ in range(40):
            mid=(lo+hi)/2;ok=self.feasible(mid);lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
        assert self.feasible(lo).all()
        return lo

def preflight():
    p=np.array([[5e5]]);d=np.array([[15e5]]);q=np.ones((1,21,1,1))*1e6;mass=t.MASS[None]
    operator=Projection(p,d,q,mass);a=operator.run()
    assert abs(float(a[0,0])-2/3)<2e-12
    # Already at all point-risk optima: every nonzero move must be disabled.
    zero=Projection(np.array([[1e6]]),np.array([[1e5]]),q,mass).run()
    assert float(zero[0,0])==0
    yes=Projection(np.array([[1e5]]),np.array([[1e5]]),q,mass).run()
    assert float(yes[0,0])==1
    separate=np.broadcast_to(np.array([1e6,2e6,2e6,2e6])[:,None,None,None],(4,21,1,1)).copy()
    robust=Projection(np.array([[1e6]]),np.array([[5e5]]),separate,mass).run()
    mixed_mass=np.tile(t.MASS,(4,1,1)).reshape(1,84,1,1)/4
    mixed=Projection(np.array([[1e6]]),np.array([[5e5]]),separate.reshape(1,84,1,1),mixed_mass).run()
    assert float(robust[0,0])==0 and float(mixed[0,0])==1
    write(OUT/'preflight.json',{'deterministic_support_root':float(a[0,0]),'analytic_root':2/3,
        'at_optimum_alpha':float(zero[0,0]),'safe_small_step_alpha':float(yes[0,0]),
        'conflicting_expert_robust_alpha':float(robust[0,0]),'same_fixture_mixture_alpha':float(mixed[0,0]),'iterations':40})

def inputs(o):
    source=t.load_base(o)
    path=OUT.parent/'batch20/postfreeze/predictions.npz'
    with np.load(path,allow_pickle=False) as f:delta=f[f'{o}_source']-source
    parents={'source':source,**{n:prediction(d,o,k) for n,(d,k) in PARENTS.items()}}
    qs=np.stack([np.sort(np.load(t.CACHE/f'origins/{o}/{name}_quantiles.npy',allow_pickle=False),axis=0) for name in t.METHODS])
    assert qs.shape==(4,21,289,30) and np.isfinite(qs).all()
    return parents,delta,qs

def build(o,arm):
    parents,raw,qs=inputs(o);outputs={};details={}
    if arm=='mixture':
        q=qs.reshape(1,84,289,30);mass=np.tile(t.MASS,(4,1,1)).reshape(1,84,1,1)/4
    else:q=qs;mass=t.MASS[None]
    for name,p in parents.items():
        delta=np.clip(raw,-.15*p,.15*p);operator=Projection(p,delta,q,mass);a=operator.run();outputs[name]=p+a*delta
        moving=abs(delta)>0
        details[name]={'active_raw_points':int(moving.sum()),'disabled_points':int(np.count_nonzero(moving&(a==0))),
            'full_points':int(np.count_nonzero(moving&(a==1))),'partial_points':int(np.count_nonzero(moving&(a>0)&(a<1))),
            'mean_alpha_on_raw_active':float(a[moving].mean()) if moving.any() else 0.,
            'retained_delta_squared_fraction':float(np.sum((a*delta)**2)/max(np.sum(delta**2),1e-30)),
            'predicted_risk_constraints_pass':bool(operator.feasible(a).all()),
            'negative_support_points':int(np.count_nonzero(q<0))}
    return parents,outputs,details

def fit_report(cases,old,new):
    rows={}
    for o in (861,1150):
        a=scores(cases[o],old[o]);b=scores(cases[o],new[o])
        rows[str(o)]={'before':keyed(a),'after':keyed(b),'gain_pct':keyed(100*(1-b/a))}
    return rows

def main():
    dest=OUT/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert (OUT/'PREDECLARED.json').exists();preflight()
    source=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    cases={o:t.truth(o,frame) for o in (861,1150)};arms={};saved={};bank={};parents={}
    write(OUT/'input_receipt.json',{'retained_source_predictions_sha256':sha(OUT.parent/'batch20/postfreeze/predictions.npz'),
        'original20contract_sha256':sha(OUT.parent/'batch20/CONTRACT.json'),'plan_sha256':sha(OUT/'PREDECLARED.json'),
        'no_new_teacher_or_combination_fit':True,'source20_remains_rejected':True})
    for arm in ('mixture','all_four'):
        bank[arm]={n:{} for n in ('source','R65','R81')};stats={};parents={n:{} for n in ('source','R65','R81')}
        for o in (861,1150):
            before,after,stats[str(o)]=build(o,arm)
            for name in parents:
                parents[name][o]=before[name];bank[arm][name][o]=after[name];saved[f'{arm}_{o}_{name}']=after[name]
        reports={n:fit_report(cases,parents[n],bank[arm][n]) for n in parents}
        minimum=min(min(row['gain_pct'].values()) for row in reports['source'].values())
        eligible=bool(minimum>=.01 and all(min(row['gain_pct'].values())>=-1e-10 for n in ('R65','R81') for row in reports[n].values()))
        arms[arm]={'reports':reports,'minimum_source_FIT_gain_pct':minimum,'eligible_before1439':eligible,'projection':stats}
        print(arm,'minFIT',minimum,'eligible',eligible,flush=True)
    chosen=max((a for a in arms if arms[a]['eligible_before1439']),key=lambda a:arms[a]['minimum_source_FIT_gain_pct'],default=None)
    write(dest,{'arms':arms,'chosen_before1439':chosen,'selection_frozen':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'fit_predictions.npz',**saved)
    if chosen is None:return
    before,after,late_stats=build(1439,chosen)
    for name in parents:parents[name][1439]=before[name];bank[chosen][name][1439]=after[name]
    full=truth_cases();reports={n:comparison(full,parents[n],bank[chosen][n]) for n in parents};own=reports['source']
    gate=bool(own['original_per_window_001pct_gate'] and min(own['pooled']['gain_pct'].values())>0 and
        all(min(r['pooled']['gain_pct'].values())>=-1e-10 and all(min(v['gain_pct'].values())>=-1e-10 for v in r['windows'].values()) for n,r in reports.items() if n!='source'))
    write(OUT/'results.json',{'chosen':chosen,'comparisons':reports,'late_projection':late_stats,'performance_gate_pass':gate,
        'late1439_built_or_scored':True,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'predictions.npz',**{f'{o}_{n}':bank[chosen][n][o] for n in parents for o in ORIGINS})
    print('Postfreeze source1439',own['windows']['1439']['gain_pct'],'qualified',gate,flush=True)

if __name__=='__main__':main()
