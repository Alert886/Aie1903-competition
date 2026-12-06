"""Replay bounded residuals and test the actual causal/metric/constraint paths."""
from round28_residual import *
from round27_verify import same_result
import copy

def main():
    d=Data();aa=load_all();screen=read(OUT/'screen.json')
    assert screen['complete'] and len(screen['rows'])==len(CONFIGS)
    protocol=read(OUT/'protocol.json');assert protocol['source']==sha(ROOT/'round28_residual.py')
    assert protocol['plan']==sha(OUT/'initial_plan.md')
    for rec in read(OUT/'inputs.json')['records']:
        o=rec['origin'];source=ROOT.parent/rec['source'];assert sha(source)==rec['sha256']
        with np.load(source) as original:np.testing.assert_array_equal(aa[o]['b'],original['b'])
        np.testing.assert_allclose(aa[o]['x'],features(d,o,aa[o]['b']),rtol=1e-12,atol=1e-12)
    checked=0;models=0;fallbacks=0;accepted_groups=0
    for row in screen['rows']:
        folder=OUT/'runs'/row['name'];ps={m:{} for m in ['direct','guarded']}
        for rec in row['records']:
            o=rec['origin'];a=aa[o];dd=np.zeros_like(a['b']);gg=dd.copy()
            assert abs(a['x']).max()<=1+1e-12
            if not rec.get('fallback'):
                assert rec['last_label']<o and rec['inner_cut']<o
                for model in read(folder/f'models_{o}.json'):
                    theta=np.asarray(model['theta']);assert abs(theta).sum()<=1+1e-7
                    for fitted in [model,model['inner_fit']]:
                        ratios=np.array(fitted['training_ratios'])
                        assert ratios[:3].max()<=1.005+1e-7 and ratios[3:].max()<=1+1e-7
                        if not fitted['accepted']:assert np.max(abs(np.array(fitted['theta'])))==0
                        fallbacks+=int(not fitted['accepted'])
                    assert model['guard_accepted']==validation_good(model['validation_ratios'])
                    accepted_groups+=int(model['guard_accepted']);targets=np.arange(30)%5==model['group']
                    dd[:,targets]=delta(a,targets,model,row)
                    if model['guard_accepted']:gg[:,targets]=dd[:,targets]
                    models+=1
                dd[~support(o)]=0;gg[~support(o)]=0
            for mode,correction in [('direct',dd),('guarded',gg)]:
                p=np.load(folder/mode/f'prediction_{o}.npy');np.testing.assert_allclose(p,a['b']+correction,rtol=1e-12,atol=1e-7)
                assert p.shape==(289,30) and np.isfinite(p).all() and p.min()>=0
                assert np.max(abs(p-a['b'])/np.maximum(a['b'],1))<=row['cap']+1e-7
                np.testing.assert_array_equal(p[envelope(a['b'])==0],a['b'][envelope(a['b'])==0])
                ps[mode][o]=p;checked+=1
        for mode in ps:same_result(assess(d,aa,ps[mode]),row[mode])
        assert row['promoted']==row['guarded']['qualifies']
    changed=copy.deepcopy(d);changed.values[1008:]=1e12
    for o in [576,720,864,1008]:
        np.testing.assert_array_equal(features(d,o,aa[o]['b']),features(changed,o,aa[o]['b']))
    pack=mature(d,aa,1008);altered=mature(changed,aa,1008)
    for k in pack:np.testing.assert_array_equal(pack[k],altered[k])
    cfg=CONFIGS[8];cells=np.arange(30)%5!=0;take=np.ones(len(pack['t']),bool)
    model=fit(pack,cells,take,cfg);model2=fit(altered,cells,take,cfg);assert model==model2
    altered={k:v.copy() for k,v in pack.items()};altered['y'][:,~cells]=1e12
    assert model==fit(altered,cells,take,cfg)
    # Last forecast point's historical same-clock feature explicitly uses only prefix values.
    for o in ALL:
        ix=np.arange(o+288-288,-1,-288);ix=ix[ix<o]
        expected=np.tanh(np.log1p(d.values[ix]).mean(0)-np.log1p(aa[o]['b'][-1]))
        np.testing.assert_allclose(aa[o]['x'][-1,:,2],expected,rtol=1e-12,atol=1e-12)
    # Exact production risk agrees with the official five formulas and true-middle diagnostics.
    rng=np.random.default_rng(42);y=np.tile([1e5,4e5,8e5,2e6,3e6],(12,1));b=y*np.array([1.2,.8,1.3,.7,1.1])
    x=rng.uniform(-1,1,(*b.shape,8));z=design(b,x,CONFIGS[-1]);theta=np.linspace(-.03,.03,8)
    risk=Risk(y,b,z,np.ones_like(y));rr,g=risk.calc(theta);p=b+z@theta
    s=metrics(y,p);ref=metrics(y,b);mid=(y>=3e5)&(y<1e6);sm=metrics(y[mid],p[mid]);rm=metrics(y[mid],b[mid])
    np.testing.assert_allclose(rr,[s[k]/ref[k] for k in KEYS]+[sm[k]/rm[k] for k in KEYS[:3]],rtol=1e-12)
    finite=np.array([(risk.calc(theta+v*1e-5)[0]-risk.calc(theta-v*1e-5)[0])/2e-5 for v in np.eye(8)]).T
    np.testing.assert_allclose(g,finite,rtol=1e-5,atol=1e-8)
    # Verify overlap inverse weights represent each timestamp once per cell.
    w=weights(pack['t'],30)
    for t in np.unique(pack['t']):np.testing.assert_allclose(w[pack['t']==t].sum(0),np.ones(30))
    for file in (OUT/'submissions').glob('*.csv'):
        table=pd.read_csv(file);assert table.shape==(289,31) and table.columns.tolist()==['timestamp',*d.columns]
        assert pd.DatetimeIndex(pd.to_datetime(table.timestamp)).equals(d.timestamps[1728:])
        assert np.isfinite(table[d.columns].values).all() and table[d.columns].values.min()>=0
    # Follow-up agreement models use separate output directories and extra tail risks.
    import round28_agreement as follow
    extra=read(follow.OUT/'screen.json');assert extra['complete'] and len(extra['rows'])==8
    assert read(follow.OUT/'protocol.json')['source']==sha(ROOT/'round28_agreement.py')
    fa={}
    for o in ALL:
        with np.load(follow.OUT/f'prepared/{o}.npz') as f:fa[o]={k:f[k] for k in f.files}
        np.testing.assert_array_equal(fa[o]['b'],aa[o]['b'])
        np.testing.assert_array_equal(fa[o]['x'][...,:8],aa[o]['x'])
        np.testing.assert_allclose(fa[o]['x'][...,8],follow.historical_agreement(d,o),rtol=1e-12,atol=1e-12)
    extra_predictions=0;extra_models=0;extra_fallbacks=0
    for row in extra['rows']:
        folder=follow.OUT/'runs'/row['name'];ps={m:{} for m in ['direct','guarded']}
        for rec in row['records']:
            o=rec['origin'];a=fa[o];dd=np.zeros_like(a['b']);gg=dd.copy()
            if not rec.get('fallback'):
                assert rec['last_label']<o
                for model in read(folder/f'models_{o}.json'):
                    theta=np.array(model['theta']);assert abs(theta).sum()<=1+1e-7
                    for fitted in [model,model['inner_fit']]:
                        r=np.array(fitted['training_ratios']);assert r[:3].max()<=1.005+1e-7 and r[3:].max()<=1+1e-7
                        extra_fallbacks+=int(not fitted['accepted'])
                    assert model['guard_accepted']==validation_good(model['validation_ratios'])
                    target=np.arange(30)%5==model['group']
                    dd[:,target]=follow.design(a['b'][:,target],a['x'][:,target],row)@theta
                    if model['guard_accepted']:gg[:,target]=dd[:,target]
                    extra_models+=1
                dd[~support(o)]=0;gg[~support(o)]=0
            for mode,correction in [('direct',dd),('guarded',gg)]:
                p=np.load(folder/mode/f'prediction_{o}.npy');np.testing.assert_allclose(p,a['b']+correction,rtol=1e-12,atol=1e-7)
                assert p.shape==(289,30) and np.isfinite(p).all() and p.min()>=0
                assert np.max(abs(p-a['b'])/np.maximum(a['b'],1))<=row['cap']+1e-7
                if row['gate']=='core':np.testing.assert_array_equal(p[(a['b']<=3e5)|(a['b']>=1e6)],a['b'][(a['b']<=3e5)|(a['b']>=1e6)])
                ps[mode][o]=p;extra_predictions+=1
        for mode in ps:same_result(assess(d,fa,ps[mode]),row[mode])
        assert row['promoted']==row['guarded']['qualifies']
    for o in [576,720,864,1008]:np.testing.assert_array_equal(follow.historical_agreement(d,o),follow.historical_agreement(changed,o))
    # Independently enumerate eligible same-clock neighbours, including step289.
    for o in ALL:
        for h in [0,288]:
            indices=[]
            for day in range(1,9):
                center=o+h-288*day
                if center<0:continue
                indices.extend(i for i in range(center-6,center+7) if 0<=i<o)
            expected=envelope(d.values[indices]).mean(0)**2
            np.testing.assert_allclose(fa[o]['x'][h,:,8],expected,rtol=1e-12)
    pack=mature(d,fa,1008);altered=mature(changed,fa,1008)
    for k in pack:np.testing.assert_array_equal(pack[k],altered[k])
    cfg=follow.CONFIGS[0];take=np.ones(len(pack['t']),bool)
    original=follow.fit(pack,cells,take,cfg);assert original==follow.fit(altered,cells,take,cfg)
    altered={k:v.copy() for k,v in pack.items()};altered['y'][:,~cells]=1e12
    assert original==follow.fit(altered,cells,take,cfg)
    y=np.tile([0.,1e5,4e5,8e5,2e6,3e6],(12,1));b=(y+1000)*np.array([1.2,1.2,.8,1.3,.7,1.1])
    x=rng.uniform(-1,1,(*b.shape,9));x[...,8]=.5;z=follow.design(b,x,cfg);theta=np.linspace(-.03,.03,8)
    risk=follow.TailRisk(y,b,z,np.ones_like(y));rr,g=risk.calc(theta);p=b+z@theta;expected=[]
    for mask,keys in [(np.ones_like(y,dtype=bool),KEYS),((y>=3e5)&(y<1e6),KEYS[:3]),(y<3e5,KEYS[:3]),(y>=1e6,KEYS[:3])]:
        s=metrics(y[mask],p[mask]);ref=metrics(y[mask],b[mask]);expected.extend(s[k]/ref[k] for k in keys)
    np.testing.assert_allclose(rr,expected,rtol=1e-12)
    finite=np.array([(risk.calc(theta+v*1e-5)[0]-risk.calc(theta-v*1e-5)[0])/2e-5 for v in np.eye(8)]).T
    np.testing.assert_allclose(g,finite,rtol=1e-5,atol=1e-8)
    write(OUT/'verification.json',dict(predictions_replayed=checked,full_models_replayed=models,
        optimization_fallbacks=fallbacks,accepted_groups=accepted_groups,future_labels_isolated=True,
        followup_predictions_replayed=extra_predictions,followup_models_replayed=extra_models,followup_optimizer_fallbacks=extra_fallbacks,
        followup_future_and_cell_isolation=True,followup_tail_risk_gradient=True,followup_historical_neighbours_checked=True,
        heldout_cell_labels_isolated=True,horizon289_lag_checked=True,exact_metrics_and_gradients=True,
        overlap_weighting_checked=True,pointwise_bounds_checked=True,outside_envelope_unchanged=True,
        scope='New residual layer conditional on frozen Round11 caches; no blind test or upstream retraining audit',
        source=sha(__file__),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
    print('VERIFIED28',checked+extra_predictions,models+extra_models,'fallbacks',fallbacks+extra_fallbacks,flush=True)

if __name__=='__main__':main()
