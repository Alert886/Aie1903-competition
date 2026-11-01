"""Export only qualifying improvements; preserve all failed experiments."""
from round06_protocol import *

BRANCHES=['pure','calibration','bias','boundary','transforms','joint','roles']

def load(row):return {o:np.load(OUT/row['name']/f'prediction_{o}.npy') for o in ORIGINS}

def main():
    register();d=Data();rows=[r for branch in BRANCHES for r in read(OUT/branch/'result.json')['rows']]
    qualified=[r for r in rows if r['qualifies'] and r.get('promotable',True)]
    assert qualified,'No qualifying improvement: keep previous primary.'
    key=lambda r:r['comparison']['gain_percent']
    primary=max(qualified,key=key);choices=[('primary',primary)]
    five=[r for r in qualified if r['comparison']['metric_wins']==5]
    if five:
        f=max(five,key=key)
        if f['name']!=primary['name']:choices.append(('five_metrics',f))
    independent=max([r for r in qualified if not r['name'].startswith(('joint/','roles/'))],key=key)
    ref=[evaluate(d,o,baseline(o)) for o in ORIGINS[:-1]];other=load(independent)
    out=ROOT/'submissions_20261101_round06';out.mkdir(exist_ok=True);exports=[]
    for label,row in choices:
        ps=load(row);checked=result(ps);assert checked['qualifies']
        np.testing.assert_allclose(checked['comparison']['gain_percent'],row['comparison']['gain_percent'],atol=1e-10,rtol=0)
        folder=OUT/'selected'/label;folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
        scores=[evaluate(d,o,ps[o]) for o in ORIGINS[:-1]]
        leave=[dict(omitted_origin=ORIGINS[i],comparison=compare([x for j,x in enumerate(scores) if i!=j],[x for j,x in enumerate(ref) if i!=j])) for i in range(6)]
        path=out/f'{TRACK}_round06_{label}.csv';csv(d,ps[1728],path);f=pd.read_csv(path)
        assert f.shape==(289,CELLS+1) and f.columns.tolist()==['timestamp',*d.columns]
        assert pd.DatetimeIndex(pd.to_datetime(f.timestamp)).equals(d.timestamps[1728:])
        assert f.notna().all().all() and np.isfinite(f[d.columns].to_numpy()).all() and (f[d.columns].to_numpy()>=0).all()
        np.testing.assert_allclose(f[d.columns].to_numpy(),ps[1728],atol=1e-8,rtol=1e-12)
        entry=dict(label=label,filename=path.name,source=row['name'],sha256=sha(path),**checked,
            fold_scores=[dict(origin=o,candidate=s,reference=r) for o,s,r in zip(ORIGINS[:-1],scores,ref)],leave_one_origin_out=leave,
            vs_best_independent=dict(name=independent['name'],comparison=compare(scores,[evaluate(d,o,other[o]) for o in ORIGINS[:-1]])),official_score=None)
        exports.append(entry)
    write(out/f'{TRACK}_summary.json',exports)
    write(OUT/'selection.json',dict(rows=rows,primary=primary['name'],best_independent=independent['name'],
        criterion='Highest mean improvement satisfying >=4 metrics, majority origins, <=2% worst regression; retain best 5-metric alternative.',
        exposed_history=True,source=sha(__file__)))
    # Fixed-window train loss and paired validation: both seeds, unchanged origins.
    diagnostics=[]
    for arm in ['harmonic1','harmonic3','frozen_harmonic3']:
        for seed in [42,1903]:
            scores={250:[],500:[]};losses={250:[],500:[]}
            for o in ORIGINS[:-1]:
                folder=OUT/'pure'/arm/f's{seed}'/str(o);meta=read(folder/'complete.json');assert meta['reload_exact']
                for h in meta['history']:
                    step=h['step'];losses[step].append(h['fixed_training_loss']);scores[step].append(evaluate(d,o,np.load(folder/f'prediction{step}.npy')))
            diagnostics.append(dict(arm=arm,seed=seed,train250=float(np.mean(losses[250])),train500=float(np.mean(losses[500])),
                validation500_vs250=compare(scores[500],scores[250])))
    write(OUT/'pure/diagnostics.json',dict(rows=diagnostics))
    print('EXPORT06',TRACK,[(x['label'],x['comparison'],x['goal_05']) for x in exports],flush=True)

if __name__=='__main__':main()
