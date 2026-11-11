"""Monotone bounded calibration; actual losses and identity penalty stay separate."""
import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'batch06'))
sys.path.insert(0,str(OUT.parent/'batch07'))
import signed_teacher as prior
import visible_training as visible
from common import ROOT,read,write,truth_cases,comparison,prediction,ORIGINS

def statistic(v,w,squared):
    if squared:return float(w@v/w.sum())
    ix=np.argsort(v,kind='stable');v=v[ix];w=w[ix]
    return float(v[np.searchsorted(np.cumsum(w),w.sum()/2,side='left')])

def pava(values,weights,squared):
    blocks=[]
    for index,(v,w) in enumerate(zip(values,weights)):
        blocks.append(([index],v,w,statistic(v,w,squared)))
        while len(blocks)>1 and blocks[-2][3]>blocks[-1][3]:
            b=blocks.pop();a=blocks.pop();v=np.r_[a[1],b[1]];w=np.r_[a[2],b[2]]
            blocks.append((a[0]+b[0],v,w,statistic(v,w,squared)))
    result=np.zeros(len(values))
    for ids,v,w,value in blocks:result[ids]=value
    assert (np.diff(result)>=0).all()
    return result,len(blocks)

def preflight():
    values=[np.array([4.,6.]),np.array([1.,3.]),np.array([7.,8.])];weights=[np.array([1.,2.]),np.array([2.,1.]),np.array([1.,1.])]
    fit,blocks=pava(values,weights,False);n=sum(map(len,values));c=np.r_[np.zeros(3),np.concatenate(weights)];rows=[];rhs=[];at=0
    for i,vs in enumerate(values):
        for y in vs:
            r=np.zeros(3+n);r[i]=1;r[3+at]=-1;rows.append(r);rhs.append(y)
            r=np.zeros(3+n);r[i]=-1;r[3+at]=-1;rows.append(r);rhs.append(-y);at+=1
    for i in range(2):
        r=np.zeros(3+n);r[i]=1;r[i+1]=-1;rows.append(r);rhs.append(0)
    ref=linprog(c,A_ub=rows,b_ub=rhs,bounds=[(None,None)]*3+[(0,None)]*n,method='highs');assert ref.success
    actual=sum(float(w@abs(v-fit[i])) for i,(v,w) in enumerate(zip(values,weights)))
    assert abs(actual-ref.fun)<1e-10
    mse,_=pava(values,weights,True);np.testing.assert_allclose(mse[:2],np.concatenate(weights[:2])@np.concatenate(values[:2])/sum(map(np.sum,weights[:2])),rtol=0,atol=1e-14)
    write(OUT/'preflight.json',{'LAD_PAVA_loss':actual,'independent_HiGHS_loss':ref.fun,'MSE_pooled_toy_pass':True})

def teachers(o,frame):
    groups=visible.visible_rows(o);ys=[];ps=[]
    for s,rows in groups.items():
        assert s+max(rows)<o;ys.append(prior.t.truth(s,frame)[rows]);ps.append(prior.t.load_base(s)[rows])
    y=np.concatenate(ys);p=np.concatenate(ps);query=prior.t.load_base(o);heads=np.empty((289,30,5));records=[]
    for j in range(30):
        order=np.argsort(p[:,j],kind='stable');bins=np.array_split(order,16);knots=np.array([np.median(p[b,j]) for b in bins]);assert (np.diff(knots)>0).all()
        risks=[np.ones(len(y)),np.ones(len(y)),1/y[:,j],(y[:,j]>=3e5)/y[:,j],(y[:,j]>=1e6)/y[:,j]]
        cell=[]
        for k,w in enumerate(risks):
            assert w.sum()>0;w=w/w.sum()*len(y);values=[];weights=[]
            for b in bins:
                keep=b[w[b]>0];values.append(np.r_[y[keep,j],p[b,j]]);weights.append(np.r_[w[keep],np.full(len(b),.25)])
            fitted,blocks=pava(values,weights,k==1)
            action=np.interp(query[:,j],knots,fitted);action=np.clip(action,.85*query[:,j],1.15*query[:,j]);heads[:,j,k]=action-query[:,j]
            grid=np.geomspace(max(p[:,j].min()*.1,1),p[:,j].max()*10,2001);test=np.clip(np.interp(grid,knots,fitted),.85*grid,1.15*grid)
            assert (np.diff(test)>=-1e-8).all()
            actual=sum(float(wb@((vb-fitted[i])**2 if k==1 else abs(vb-fitted[i]))) for i,(vb,wb) in enumerate(zip(values,weights)))
            cell.append({'risk_index':k,'knot_x':knots.tolist(),'knot_y':fitted.tolist(),'pava_blocks':blocks,
                'actual_training_weight_sum':float(w.sum()),'identity_penalty_weight_sum':.25*len(y),'full_penalized_training_objective':actual,
                'dense_monotonic_and_bounds_check':True})
        records.append({'cell':j,'models':cell})
    metadata={'origin':o,'training_time_rows':len(y),'max_training_label':max(s+max(r) for s,r in groups.items()),
        'source_origins':list(groups),'identity_penalty_not_observed_data':True,'no_new_sunday_access':True,'cells':records}
    folder=OUT/'trained';folder.mkdir(exist_ok=True);write(folder/f'{o}.json',metadata)
    return heads,metadata

def main():
    if (OUT/'selection.json').exists():raise FileExistsError(OUT/'selection.json')
    assert (OUT/'PREDECLARED.json').exists();preflight()
    path=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(path,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    bank={};metadata={};saved={}
    for o in (861,1150):bank[o],metadata[str(o)]=teachers(o,frame);saved[str(o)]=bank[o]
    fit=prior.fit(frame,bank);control=read(OUT.parent/'batch13/selection.json')['arms']['direct'];increment=fit['min_fit_gain_pct']-control['min_fit_gain_pct']
    eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    write(OUT/'selection.json',{'nonlinear':fit,'frozen_scalar_control':control,'nonlinear_increment_pp':increment,
        'eligible_before1439':eligible,'selection_frozen':True,'training_origins':list(metadata),'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'fit_heads.npz',**saved)
    print({'nonlinear_minFIT_pct':fit['min_fit_gain_pct'],'scalar_minFIT_pct':control['min_fit_gain_pct'],'increment_pp':increment,'eligible_before1439':eligible},flush=True)
    # Eligible recipe must be separately frozen/reviewed before missing1439 work.
if __name__=='__main__':main()
