"""Post-screen composition of the robust Toto gate and a bounded tiny-flow gate.

Selection uses exposed historical folds and is not an independent holdout.
The underlying learned gate still fits only labels visible before each origin.
"""
from round09_gate import *
import itertools

def prediction(a,robust,c):
    p=a['b']+c['robust']*(robust-a['b'])+c['toto']*a['delta']
    w=c['mape_weight']/(1+(a['b']/c['threshold'])**4)
    return np.maximum((1-w)*p+w*a['m'],0)

def main():
    d=Data();aa={o:load(o) for o in ALL}
    rr={o:np.load(OUT/'constrained_robust_minimax/shrink1'/f'prediction_{o}.npy') for o in ALL}
    refs=[evaluate(d,o,aa[o]['b']) for o in ORIGINS];rows=[]
    for robust,toto,mw,threshold in itertools.product([.5,1.],[0,.25,.5,.75],[0,.1,.3,.5,.75,1.],[300,1000,1500,2000]):
        if mw==0 and threshold!=300:continue
        cfg=dict(robust=robust,toto=toto,mape_weight=mw,threshold=threshold)
        scores=[evaluate(d,o,prediction(aa[o],rr[o],cfg)) for o in ORIGINS];c=compare(scores,refs)
        row=dict(config=cfg,comparison=c,qualifies=qualifies(c,6),all_five=c['metric_wins']==5 and c['fold_wins']>3 and c['worst_regression']<=2,
            scores=scores,mean_metrics={k:float(np.mean([s[k] for s in scores])) for k in KEYS})
        rows.append(row)
    ref_array=np.array([[r[k] for k in KEYS] for r in refs])
    for row in rows:
        ratios=np.array([[s[k] for k in KEYS] for s in row['scores']])/ref_array
        row['minimum_leave_one_origin_gain']=float(min((100*(1-np.delete(ratios,i,0).mean(0))).min() for i in range(6)))
    # The unconstrained winner improved one metric by only 0.000534%, which
    # is too fragile to promote. This is an additional post-screen filter,
    # explicitly not a new untouched validation set or significance test.
    eligible=[r for r in rows if r['all_five'] and min(r['comparison']['metric_gains'].values())>=.02 and r['minimum_leave_one_origin_gain']>0]
    best=max(eligible,key=lambda r:r['comparison']['gain_percent']) if eligible else None
    write(OUT/'composition.json',dict(rows=rows,best=best,source=sha(__file__),exposed_history=True,selection=f'post-screen {len(rows)} compositions; minimum mean metric gain .02%; all-five after dropping any one origin; expanded at initial boundary'))
    if best:
        folder=OUT/'selected';folder.mkdir(exist_ok=True)
        for o in ALL:np.save(folder/f'prediction_{o}.npy',prediction(aa[o],rr[o],best['config']))
        print('SELECTED09',json.dumps(best),flush=True)

if __name__=='__main__':main()
