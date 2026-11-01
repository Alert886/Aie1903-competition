"""Review separate branches before promoting a joint fusion; no submission calls."""
from round05_protocol import *

def arrays_for(row):
    if row['type']=='ablation':
        a=row['record'];out={}
        for o in ORIGINS:
            q=np.load(OUT/'hybrid'/a['expert']/f'quantiles_{o}.npy');b=baseline(o)
            p=np.load(OUT/'hybrid'/a['expert']/f'point_{o}.npy') if a['decision']=='risk' else .5*(q[3]+q[4])
            w=1/(1+(q[6]-q[2])/np.maximum(b,THRESHOLDS[0])) if a['confidence'] else 1.
            out[o]=b+.2*w*np.clip(p-b,-.25*b,.25*b)
        return out
    return {o:np.load(ROOT/row['directory']/f'prediction_{o}.npy') for o in ORIGINS}

def main():
    register();d=Data();rows=[]
    for r in read(OUT/'hybrid/result.json')['rows']:
        rows.append(dict(type='hybrid',name=r['name'],directory=str((OUT/'hybrid'/r['name']).relative_to(ROOT)),**r['risk']))
    for r in read(OUT/'hybrid_ablation/result.json')['rows']:
        rows.append(dict(type='ablation',name=f"{r['expert']}_{r['decision']}_confidence{r['confidence']}",record=r,**{k:r[k] for k in ['comparison','qualifies','goal_05']}))
    for r in read(OUT/'expected_risk/result.json')['rows']:
        assert all(record['converged'] for record in r['records']), 'Expected-risk solver did not converge'
        rows.append(dict(type='hybrid',name='expected_'+r['name'],
            directory=str((OUT/'expected_risk'/r['name']).relative_to(ROOT)),
            **{k:r[k] for k in ['comparison','qualifies','goal_05']}))
    for r in read(OUT/'pure/result.json')['rows']:
        rows.append(dict(type='pure',name=r['name'],directory=str((OUT/'pure/ensemble'/r['name']).relative_to(ROOT)),**r['fixed_fusion']))
    for r in read(OUT/'fusion/result.json')['rows']:
        rows.append(dict(type='joint' if r['branch']=='joint' else r['branch'],name=f"{r['branch']}_{r['mode']}",
            directory=str((OUT/'fusion'/f"{r['branch']}_{r['mode']}").relative_to(ROOT)),**{k:r[k] for k in ['comparison','qualifies','goal_05']}))
    def best(candidates):
        return max(candidates,key=lambda r:(r['comparison']['metric_wins']==5,r['comparison']['gain_percent'],-r['comparison']['worst_regression'])) if candidates else None
    separate=best([r for r in rows if r['type']!='joint' and r['qualifies']])
    assert separate is not None,'No qualifying candidate; preserve the frozen reference.'
    selected=separate;parent_predictions=arrays_for(separate);joint_reviews=[]
    for row in [r for r in rows if r['type']=='joint']:
        p=arrays_for(row)
        relative=compare([evaluate(d,o,p[o]) for o in ORIGINS[:-1]],[evaluate(d,o,parent_predictions[o]) for o in ORIGINS[:-1]])
        adopt=row['qualifies'] and qualifies(relative,6)
        joint_reviews.append(dict(name=row['name'],vs_best_separate=relative,adopt=adopt))
        if adopt and row['comparison']['gain_percent']>selected['comparison']['gain_percent']:selected=row
    conservative=best([r for r in rows if r['qualifies'] and r['comparison']['worst_regression']<=0])
    choices=[('primary',selected)]
    if conservative is not None and conservative['name']!=selected['name']:choices.append(('all_fold_metrics',conservative))
    gain_best=max([r for r in rows if r['qualifies']],key=lambda r:r['comparison']['gain_percent'])
    if gain_best['comparison']['gain_percent']>selected['comparison']['gain_percent']+1e-10 and all(r['name']!=gain_best['name'] for _,r in choices):
        choices.append(('gain_alternative',gain_best))
    out=ROOT/'submissions_20261101_round05';out.mkdir(exist_ok=True);exported=[]
    for label,row in choices:
        predictions=arrays_for(row);folder=OUT/'selected'/label;folder.mkdir(parents=True,exist_ok=True)
        for o,p in predictions.items():np.save(folder/f'prediction_{o}.npy',p)
        recomputed=result(predictions);assert recomputed['qualifies']
        np.testing.assert_allclose(recomputed['comparison']['gain_percent'],row['comparison']['gain_percent'],rtol=0,atol=1e-10)
        path=out/f'{TRACK}_round05_{label}.csv';csv(d,predictions[1728],path)
        f=pd.read_csv(path);assert f.shape==(289,CELLS+1) and f.notna().all().all()
        assert f.columns.tolist()==['timestamp',*d.columns]
        assert pd.DatetimeIndex(pd.to_datetime(f.timestamp)).equals(d.timestamps[1728:])
        np.testing.assert_allclose(f[d.columns].to_numpy(),predictions[1728],rtol=1e-12,atol=1e-8)
        entry=dict(label=label,filename=path.name,source=row,sha256=sha(path),**recomputed,official_score=None)
        if TRACK=='grid273':
            other=RUN/'paired_decision_20261101'
            entry['vs_previous_balanced_default']=dict(reference=str(other.relative_to(ROOT)),
                comparison=compare([evaluate(d,o,predictions[o]) for o in ORIGINS[:-1]],
                    [evaluate(d,o,np.load(other/f'prediction_{o}.npy')) for o in ORIGINS[:-1]]))
        exported.append(entry)
    write(out/f'{TRACK}_summary.json',exported)
    write(OUT/'selection.json',dict(candidates=rows,best_separate=separate,joint_reviews=joint_reviews,
        selected=selected,exported=exported,warning='Selection on exposed historical intervals; not independent validation.'))
    print('SELECTED05',TRACK,selected['name'],selected['comparison'],'GOAL',selected['goal_05'],flush=True)
    print('JOINT_REVIEW05',TRACK,joint_reviews,flush=True)

if __name__=='__main__':main()
