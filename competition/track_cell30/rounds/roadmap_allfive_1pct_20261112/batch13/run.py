"""Actual-prefix empirical scale risks and real-block reliability shrinkage."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch06'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch07'))
import signed_teacher as prior
import visible_training as visible
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent

def median(x,w):
    ix=np.argsort(x,kind='stable');x=x[ix];w=w[ix]
    assert w.sum()>0
    return float(x[np.searchsorted(np.cumsum(w),w.sum()/2,side='left')])

def beta(y,p):
    out=np.zeros((30,5));supported=np.zeros((30,5),bool)
    for j in range(30):
        a=y[:,j];b=p[:,j];ratio=a/b
        for k,mask in enumerate((a>0,a>0,a>0,a>=3e5,a>=1e6)):
            if mask.sum()<20:continue
            if k==1:value=np.dot(b[mask],a[mask])/np.dot(b[mask],b[mask])
            else:value=median(ratio[mask],b[mask] if k==0 else b[mask]/a[mask])
            out[j,k]=np.clip(value-1,-.15,.15);supported[j,k]=True
    return out,supported

def heads(o,frame):
    groups=visible.visible_rows(o);ys=[];ps=[];block=[];valid=[]
    for s,rows in groups.items():
        # These rows are all strictly earlier than current forecast origin.
        assert s+max(rows)<o
        y=prior.t.truth(s,frame)[rows];p=prior.t.load_base(s)[rows]
        ys.append(y);ps.append(p);b,m=beta(y,p);block.append(b);valid.append(m)
    pooled,ok=beta(np.concatenate(ys),np.concatenate(ps));b=np.stack(block);vld=np.stack(valid)
    reliability=np.zeros((30,5))
    for j in range(30):
        for k in range(5):
            values=b[vld[:,j,k],j,k]
            if len(values)<2 or not ok[j,k] or not np.all(values*np.sign(pooled[j,k])>0):continue
            variance=float(np.var(values,ddof=1)/len(values));signal=max(float(np.mean(values)**2)-variance,0.)
            reliability[j,k]=signal/(signal+variance+1e-4)
    p=prior.t.load_base(o)
    result={'direct':p[...,None]*pooled[None], 'reliable':p[...,None]*(pooled*reliability)[None]}
    metadata={'origin':o,'actual_blocks':list(groups),'label_count':sum(map(len,groups.values())),
        'maximum_visible_label':max(s+max(rows) for s,rows in groups.items()),'target_rows_deduplicated':True,
        'pooled_beta':pooled.tolist(),'block_beta':b.tolist(),'block_supported':vld.tolist(),'reliability':reliability.tolist(),
        'no_new_sunday_access':True,'no_current_window_truth':True}
    return result,metadata

def main():
    path=OUT/'selection.json'
    if path.exists():raise FileExistsError(path)
    assert (OUT/'PREDECLARED.json').exists()
    source=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    bank={'direct':{},'reliable':{}};metadata={};saved={}
    for o in (861,1150):
        result,metadata[str(o)]=heads(o,frame)
        for name,d in result.items():bank[name][o]=d;saved[f'{o}_{name}']=d
    fit={name:prior.fit(frame,d) for name,d in bank.items()};increment=fit['reliable']['min_fit_gain_pct']-fit['direct']['min_fit_gain_pct']
    eligible=[name for name,j in fit.items() if j['success'] and j['min_fit_gain_pct']>=.1 and (name=='direct' or increment>=.01)]
    chosen=max(eligible,key=lambda name:fit[name]['min_fit_gain_pct'],default=None)
    write(path,{'arms':fit,'reliable_increment_pp':increment,'chosen_before1439':chosen,'selection_frozen':True,
        'causal_heads':metadata,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'fit_heads.npz',**saved)
    print({name:{'minFIT_gain_pct':v['min_fit_gain_pct'],'fit_success':v['success']} for name,v in fit.items()},flush=True)
    if chosen is None:return
    late,late_meta=heads(1439,frame);weights=np.array(fit[chosen]['signed_weights']);base={o:prior.t.load_base(o) for o in ORIGINS}
    delta={o:(late[chosen] if o==1439 else bank[chosen][o])@weights for o in ORIGINS}
    cases=truth_cases();own=comparison(cases,base,{o:base[o]+delta[o] for o in ORIGINS});transfers={}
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
