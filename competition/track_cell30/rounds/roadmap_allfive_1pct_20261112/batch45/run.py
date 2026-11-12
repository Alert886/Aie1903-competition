"""Prospective paired masked decisions from an actual-past empirical ratio law."""
import sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch07'))
import visible_training as visible
import signed_teacher as prior
from common import ROOT,read,write,ORIGINS,truth_cases,comparison,prediction

THRESHOLDS=(300000.,1000000.)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def median(values,weights):
    order=np.argsort(values,kind='stable');x=values[order];w=weights[order]
    assert len(x)>0 and np.isfinite(x).all() and np.isfinite(w).all() and (w>=0).all() and w.sum()>0
    return float(x[np.searchsorted(np.cumsum(w),w.sum()/2,side='left')])

def actions(ratio,old_y,parent,arm):
    assert ratio.shape==old_y.shape and ratio.ndim==2 and parent.ndim==2 and ratio.shape[1]==parent.shape[1]
    assert arm in ('past_cohort','query_masked')
    assert np.isfinite(ratio).all() and (ratio>0).all() and np.isfinite(parent).all() and (parent>0).all()
    out=np.empty((*parent.shape,5));counts=np.zeros((*parent.shape,2),dtype=np.int32)
    for c in range(parent.shape[1]):
        r=ratio[:,c];w=1/r;mid=median(r,np.ones(len(r)))
        out[:,c,0]=parent[:,c]*mid;out[:,c,1]=parent[:,c]*r.mean();out[:,c,2]=parent[:,c]*median(r,w)
        for k,t in enumerate(THRESHOLDS):
            for h,p in enumerate(parent[:,c]):
                keep=old_y[:,c]>=t if arm=='past_cohort' else r>=t/p
                counts[h,c,k]=int(keep.sum())
                out[h,c,k+3]=p*(median(r[keep],w[keep]) if keep.sum()>=20 else mid)
    assert np.isfinite(out).all() and (out>0).all()
    return out,counts

def fixtures():
    ratios=np.tile(np.array([.2,.5,.8,1.,1.5,3.]),20)[:,None]
    parent=np.array([[2e5],[5e5],[2e6]])
    a,n=actions(ratios,ratios*5e5,parent,'query_masked');maxgap=0.;checked=0;fallback=0
    for h,p in enumerate(parent[:,0]):
        support=ratios[:,0]*p
        for k in range(5):
            mask=np.ones(len(support),bool) if k<3 else support>=THRESHOLDS[k-3]
            if k>=3 and mask.sum()<20:
                assert a[h,0,k]==a[h,0,0];fallback+=1;continue
            candidate=np.r_[np.unique(support),support.mean()]
            err=abs(candidate[:,None]-support[None])
            risk=(err**2).mean(1) if k==1 else ((err[:,mask]/support[None,mask]).mean(1) if k>=2 else err.mean(1))
            e=abs(a[h,0,k]-support)
            actual=float(np.mean(e**2)) if k==1 else float(np.mean(e[mask]/support[mask]) if k>=2 else np.mean(e))
            gap=(actual-risk.min())/max(1,abs(float(risk.min())))
            assert gap<1e-12,(h,k,gap);maxgap=max(maxgap,float(abs(gap)));checked+=1
    constant=np.array([[5e5]])
    x,_=actions(ratios,ratios*5e5,constant,'query_masked');y,_=actions(ratios,ratios*5e5,constant,'past_cohort')
    np.testing.assert_array_equal(x,y)
    old_p=np.tile(np.array([2e5,2e6]),60)[:,None]
    x,_=actions(ratios,ratios*old_p,parent,'query_masked');y,_=actions(ratios,ratios*old_p,parent,'past_cohort')
    np.testing.assert_array_equal(x[...,:3],y[...,:3]);changed=int(np.count_nonzero(x[...,3:]!=y[...,3:]));assert changed>0
    write(HERE/'preflight.json',{'passed':True,'direct_risk_enumeration_cases':checked,'explicit_fallback_cases':fallback,
        'maximum_relative_risk_gap':maxgap,'constant_P_paired_identity':True,'heterogeneous_P_masked_changes':changed,
        'first_three_paired_actions_bitwise_identical':True,'outer_truth_used':False})

def history(o,frame):
    ys=[];ps=[];times=[];issued=[]
    for source,rows in visible.visible_rows(o).items():
        index=source+np.asarray(rows,int);assert index.max()<o and source<o
        y=frame.iloc[index-290].to_numpy(dtype=float);p=prior.t.load_base(source)[rows]
        assert y.shape==p.shape and (y>0).all() and (p>0).all()
        ys.append(y);ps.append(p);times.extend(index);issued.extend([source]*len(index))
    y=np.concatenate(ys);p=np.concatenate(ps);times=np.asarray(times);issued=np.asarray(issued)
    assert np.array_equal(times,np.arange(336,o)) and (issued<=times).all()
    ratio=y/p;assert np.isfinite(ratio).all() and (ratio>0).all()
    return ratio,y,p,times,issued

def delta(r,y,p,arm):
    a,counts=actions(r,y,p,arm)
    return np.clip(a-p[...,None],-.15*p[...,None],.15*p[...,None]),a,counts

def main():
    if (HERE/'selection.json').exists():raise FileExistsError('Frozen selection already exists')
    fixtures();source=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0,nrows=1150-290)
    assert (pd.to_datetime(frame.index).dayofweek<5).all()
    bank={a:{} for a in ('past_cohort','query_masked')};saved={};meta={}
    for o in (861,1150):
        r,y,p,t,s=history(o,frame);parent=prior.t.load_base(o)
        saved.update({f'{o}_ratio':r,f'{o}_old_y':y,f'{o}_old_p':p,f'{o}_history_times':t,f'{o}_issued':s})
        for arm in bank:
            d,a,count=delta(r,y,parent,arm);bank[arm][o]=d
            saved.update({f'{o}_{arm}':d,f'{o}_{arm}_actions':a,f'{o}_{arm}_mask_counts':count})
        np.testing.assert_array_equal(saved[f'{o}_past_cohort_actions'][...,:3],saved[f'{o}_query_masked_actions'][...,:3])
        meta[str(o)]={'history_times':len(t),'max_history_target':int(t.max()),'sources':np.unique(s).tolist(),
            'first_three_actions_bitwise_identical':True,'actual_changed_masked_actions':int(np.count_nonzero(saved[f'{o}_past_cohort_actions'][...,3:]!=saved[f'{o}_query_masked_actions'][...,3:])),
            'main_support_count_minimum':int(saved[f'{o}_query_masked_mask_counts'].min()),
            'main_support_lt20_fallback_count':int(np.count_nonzero(saved[f'{o}_query_masked_mask_counts']<20)),
            'new_sunday_access':False,'current_window_labels_used_for_teacher':False}
    np.savez_compressed(HERE/'fit_heads.npz',**saved);write(HERE/'causal_history.json',meta)
    # Teachers freeze before outer labels become available to the selector.
    fit_frame=pd.read_csv(source,index_col=0,nrows=1150-290+289)
    fits={a:prior.fit(fit_frame,b) for a,b in bank.items()}
    old=read(HERE.parent/'batch13/selection.json')['arms']['direct']['min_fit_gain_pct']
    inc=fits['query_masked']['min_fit_gain_pct']-max(fits['past_cohort']['min_fit_gain_pct'],old)
    eligible=bool(all(f['success'] for f in fits.values()) and fits['query_masked']['min_fit_gain_pct']>=.1 and inc>=.01)
    write(HERE/'selection.json',{'arms':fits,'minimum_increment_over_control_and13_pp':inc,'frozen13_direct_minFIT_gain_pct':old,
        'chosen_before1439':'query_masked' if eligible else None,'eligible_before1439':eligible,'selection_frozen':True,
        'plan_sha256':sha(HERE/'PREDECLARED.json'),'control_not_fallback':True,'late1439_built_or_scored':False,
        'accepted_upgrade':False,'official_submission':False})
    print('Empiricalratio FIT',{a:f['min_fit_gain_pct'] for a,f in fits.items()},'increment',inc,'eligible',eligible,flush=True)
    if not eligible:return
    theta=np.array(fits['query_masked']['signed_weights']);write(HERE/'FREEZE.json',{'weights':theta.tolist(),'plan_sha256':sha(HERE/'PREDECLARED.json')})
    frame=pd.read_csv(source,index_col=0,nrows=1439-290);r,y,p,t,s=history(1439,frame)
    np.savez_compressed(HERE/'late_history.npz',ratio=r,old_y=y,old_p=p,history_times=t,issued=s)
    cases=truth_cases();parents={'source':{o:prior.t.load_base(o) for o in ORIGINS},
        'R65':{o:prediction('round65_cell30_seven_family_grand_pareto_20261104',o,'causal_selected') for o in ORIGINS},
        'R81':{o:prediction('round81_cell30_eight_phase_harmonic_bayes_20261104',o,'c30_r81_eight_phase_ultra_mae_rmse') for o in ORIGINS}}
    results={};preds={}
    for name,parent in parents.items():
        candidate={}
        for o in ORIGINS:
            rr,yy=(r,y) if o==1439 else (saved[f'{o}_ratio'],saved[f'{o}_old_y'])
            d,_,_=delta(rr,yy,parent[o],'query_masked');candidate[o]=parent[o]+d@theta;preds[f'{o}_{name}']=candidate[o]
        results[name]=comparison(cases,parent,candidate)
    own=results['source'];gate=bool(own['original_per_window_001pct_gate'] and min(own['pooled']['gain_pct'].values())>0 and
        all(min(c['pooled']['gain_pct'].values())>=-1e-10 and all(min(w['gain_pct'].values())>=-1e-10 for w in c['windows'].values()) for n,c in results.items() if n!='source'))
    write(HERE/'results.json',{'comparisons':results,'performance_gate_pass':gate,'late1439_built_or_scored':True,
        'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(HERE/'predictions.npz',**preds)
    print('Empiricalratio late source',own['windows']['1439']['gain_pct'],'qualified',gate,flush=True)
if __name__=='__main__':main()
