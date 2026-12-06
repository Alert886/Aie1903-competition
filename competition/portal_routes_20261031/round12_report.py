"""Report the same-pool comparison; never promote an unqualified gate."""
from round12_data import *

def main():
    d=Data();aa={o:load(o) for o in ALL};rows=[];run_records=[]
    for budget in [.1,1.]:
        for matched in [False,True]:
            label=('equal_matched_' if matched else 'equal_')+str(budget);ps={}
            for o,a in aa.items():
                p=(1-budget)*a['p'][...,0]+budget*a['p'].mean(-1)
                if matched:
                    support=max([min(289,o-s) for s in ORIGINS if s<o],default=0);p[support:]=a['p'][support:,...,0]
                ps[o]=p
            rows.append(dict(name=label,kind='control',**assess(ps)))
    for path in sorted((OUT/'runs').glob('*/result.json')):
        r=read(path);run_records.append(r)
        for mode in ['direct','guarded']:
            ps={o:np.load(path.parent/mode/f'prediction_{o}.npy') for o in ALL};recomputed=assess(ps)
            np.testing.assert_allclose(recomputed['comparison']['gain_percent'],r['results'][mode]['comparison']['gain_percent'],atol=1e-10,rtol=0)
            rows.append(dict(name=path.parent.name+'/'+mode,kind=r['kind'],budget=r['budget'],risk=r.get('risk','equal'),seed=r['seed'],**recomputed))
    exported=[];ensembles=[]
    for budget,risk in [(1.,'equal'),(.1,'balanced')]:
        members=[f'mlp_b{budget}_s{s}'+('' if risk=='equal' else '_riskbalanced') for s in [42,1903,2026]]
        for mode in ['direct','guarded']:
            ps={};stats=[];label=f'mlp_{risk}_b{budget}_3seed_{mode}';folder=OUT/'ensembles'/label;folder.mkdir(parents=True,exist_ok=True)
            for o,a in aa.items():
                members_w=[]
                for member in members:
                    if o==576:w=np.zeros_like(a['p']);w[...,0]=1
                    else:
                        w=np.load(OUT/'runs'/member/f'weights_{o}.npy')
                        if mode=='guarded':
                            rec=next(r for r in read(OUT/'runs'/member/'result.json')['records'] if r['origin']==o)
                            if not rec['chosen']['accepted']:w=np.zeros_like(w);w[...,0]=1
                    members_w.append(w)
                weights=np.mean(members_w,axis=0);np.testing.assert_allclose(weights.sum(-1),1,rtol=0,atol=1e-12);assert weights.min()>=0
                ps[o]=(a['p']*weights).sum(-1);np.save(folder/f'prediction_{o}.npy',ps[o]);np.save(folder/f'weights_{o}.npy',weights)
                stats.append(dict(origin=o,mean_weights=dict(zip(NAMES,weights.mean((0,1)).tolist())),std_weights=dict(zip(NAMES,weights.std((0,1)).tolist()))))
            row=dict(name=label,kind='mlp_ensemble',members=members,**assess(ps),weights=stats);rows.append(row);ensembles.append(row)
            if mode=='direct':
                target=OUT/'research'/f'{TRACK}_MLP_{risk.upper()}_3SEED_RESEARCH.csv';target.parent.mkdir(exist_ok=True);csv(d,ps[1728],target)
                frame=pd.read_csv(target);assert frame.shape==(289,CELLS+1) and frame.columns.tolist()==['timestamp',*d.columns]
                assert pd.DatetimeIndex(pd.to_datetime(frame.timestamp)).equals(d.timestamps[1728:])
                v=frame[d.columns].to_numpy();assert np.isfinite(v).all() and (v>=0).all();np.testing.assert_allclose(v,ps[1728],rtol=1e-12,atol=1e-8)
                exported.append(dict(file=target.name,sha256=sha(target),qualifies=row['qualifies'],research_only=True))
    qualified=[r for r in rows if r['qualifies'] and r['kind']!='control']
    reference=assess({o:a['p'][...,0] for o,a in aa.items()})
    diagnostics=[]
    for r in run_records:
        if r['kind']!='mlp':continue
        for rec in r['records']:
            if rec.get('fit') is False:continue
            t=rec['trace'][-1];diagnostics.append(dict(budget=r['budget'],risk=r.get('risk','equal'),seed=r['seed'],origin=rec['origin'],
                train_mean_ratio=float(np.mean(t['train_ratios'])),valid_mean_ratio=float(np.mean(t['valid_ratios'])),chosen=rec['chosen']))
    # Error correlations describe complementarity; they are not fitting labels.
    errors=np.concatenate([(aa[o]['p']-d.values[o:o+289,...,None]).reshape(-1,5) for o in ORIGINS])
    result=dict(track=TRACK,reference=reference,rows=rows,ensembles=ensembles,qualified_names=[r['name'] for r in qualified],
        recommended='retain_current' if not qualified else max(qualified,key=lambda r:r['comparison']['gain_percent'])['name'],
        error_correlations=np.corrcoef(errors.T).tolist(),names=NAMES,diagnostics=diagnostics,exports=exported,
        configurations=len(run_records),outer_fits=sum(sum(v.get('fit') is not False for v in r['records']) for r in run_records),
        elapsed_training_seconds=sum(r['seconds'] for r in run_records),exposed_history=True,official_submission=False,source=sha(__file__))
    write(OUT/'comparison.json',result)
    print('REPORT12',TRACK,'qualified',result['qualified_names'],flush=True)
    for row in ensembles:
        print(row['name'],row['comparison'],row['mean_metrics'],flush=True)

if __name__=='__main__':main()
