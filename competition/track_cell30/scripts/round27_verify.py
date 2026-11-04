"""Replay every delivered gate and audit the causal specialist selection."""
from round27_gate import *
import copy,platform,scipy

def same_result(a,b):
    """Allow machine-precision reduction differences across NumPy/OS versions."""
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same_result(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b):same_result(u,v)
    elif isinstance(a,float):np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10)
    else:assert a==b

def main():
    d=Data();aa={o:load(o) for o in ALL};screen=read(OUT/'gate_screen.json');assert screen['complete'] and len(screen['rows'])==16
    specialist=read(OUT/'specialists.json');predictions=0;models_checked=0;maxdiff=0.;optimizer_failures=0;classifier_failures=0
    for row in screen['rows']:
        direct={};guarded={};folder=OUT/'gates'/row['name']
        for rec in row['records']:
            o=rec['origin'];a=aa[o];dd=np.zeros_like(a['b']);gg=dd.copy()
            if not rec.get('fallback'):
                assert rec['last_label']<o and rec['inner_cut']<o
                for m in read(folder/f'models_{o}.json'):
                    target=np.arange(30)%5==m['group'];c=np.array(m['coefficients'])
                    assert c.min()>=0 and c.reshape(-1,5).sum(1).max()<=row['budget']+1e-7
                    assert max(m['training_ratios'][:5])<=1.02+1e-7
                    if row['guard']=='middle':assert max(m['training_ratios'][5:])<=1+1e-7
                    r=np.array(m['validation_ratios']);expected=bool(r[:5].mean()<1 and (r[:5]<1).sum()>=4 and r[:5].max()<=1.02 and (row['guard']!='middle' or r[5:].max()<=1))
                    assert expected==m['guard_accepted']
                    dd[:,target]=predict_delta(a,target,m)
                    if expected:gg[:,target]=dd[:,target]
                    optimizer_failures+=int(not m['accepted'])+int(not m['inner_fit']['accepted'])
                    classifier_failures+=int(m['calibration'].get('success',True) is False);models_checked+=1
                dd[~support(o)]=0;gg[~support(o)]=0
            for mode,delta,collection in [('direct',dd,direct),('guarded',gg,guarded)]:
                p=np.load(folder/mode/f'prediction_{o}.npy');replay=a['b']+delta
                np.testing.assert_allclose(p,replay,rtol=1e-12,atol=1e-7);maxdiff=max(maxdiff,float(abs(p-replay).max()))
                assert p.shape==(289,30) and np.isfinite(p).all() and p.min()>=0
                assert np.max(abs(p-a['b'])/np.maximum(a['b'],1))<=row['budget']*.5+1e-7
                collection[o]=p;predictions+=1
            np.testing.assert_allclose(features(d,o,a['p']),a['x'],rtol=1e-12,atol=1e-12)
        same_result(assess(d,aa,direct),row['direct']);same_result(assess(d,aa,guarded),row['guarded'])
    # Verify each specialist choice uses only already mature labels.
    pools={}
    for o in ALL:
        with np.load(OUT/f'candidate_pool/{o}.npz') as f:pools[o]={k:f[k] for k in f.files}
    for rec in specialist['selections']:
        o=rec['origin'];task=rec['task'];k=TASKS.index(task);records=[]
        for s in ORIGINS:
            if s<o:
                n=min(289,o-s);records.append((d.values[s:s+n],pools[s][task][:n],np.arange(s,s+n)))
        chosen=9
        if records:
            y,p,t=[np.concatenate(v) for v in zip(*records)]
            if len(np.unique(t))>=288:
                costs=[weighted_metric(y,p[...,j],weights(t,30),k) for j in range(12)]
                np.testing.assert_allclose(costs,rec['costs'],rtol=1e-12);chosen=int(np.argmin(costs));assert rec['last_label']<o
        assert specialist['names'][chosen]==rec['chosen']
        np.testing.assert_array_equal(aa[o]['p'][...,k+1],pools[o][task][...,chosen])
    # Exact metric formula and analytic derivative independent checks.
    y=np.tile([1e5,4e5,8e5,2e6,3e6],(12,1));b=y*np.array([1.2,.8,1.3,.7,1.1]);rng=np.random.default_rng(42)
    x=rng.uniform(-.02,.02,(*b.shape,15))*b[...,None];c=np.linspace(.01,.09,15);risk=Risk(y,b,x,np.ones_like(y));rr,g=risk.calc(c)
    p=b+x@c;s=metrics(y,p);ref=metrics(y,b);mid=(y>=3e5)&(y<1e6);sm=metrics(y[mid],p[mid]);rm=metrics(y[mid],b[mid])
    np.testing.assert_allclose(rr,[s[k]/ref[k] for k in KEYS]+[sm[k]/rm[k] for k in KEYS[:3]],rtol=1e-12)
    grad=np.array([(risk.calc(c+v*1e-5)[0]-risk.calc(c-v*1e-5)[0])/2e-5 for v in np.eye(15)]).T
    np.testing.assert_allclose(g,grad,rtol=1e-5,atol=1e-8)
    xx=rng.normal(size=(25,5));logb=np.log1p(np.geomspace(1,1e12,25));target=np.arange(25)%3;w=np.ones(25)/25;theta=rng.normal(size=5)*.1
    _,grad=anchored_objective(theta,xx,logb,target,w)
    finite=np.array([(anchored_objective(theta+v*1e-5,xx,logb,target,w)[0]-anchored_objective(theta-v*1e-5,xx,logb,target,w)[0])/2e-5 for v in np.eye(5)])
    np.testing.assert_allclose(grad,finite,rtol=1e-5,atol=1e-8)
    changed=copy.deepcopy(d);changed.values[1008:]=1e12
    pack=mature(d,aa,1008);pack2=mature(changed,aa,1008)
    for k in pack:np.testing.assert_array_equal(pack[k],pack2[k])
    for o in [576,720,864,1008]:np.testing.assert_array_equal(features(d,o,aa[o]['p']),features(changed,o,aa[o]['p']))
    cells=np.arange(30)%5!=0;altered={k:v.copy() for k,v in pack.items()};altered['y'][:,~cells]=1e12;take=np.ones(len(pack['t']),bool)
    cal=calibrate(pack,cells,take,'classifier');cal2=calibrate(altered,cells,take,'classifier');assert cal==cal2
    cfg=next(c for c in CONFIGS if c['name']=='classifier_b0.1_middle')
    fitted=fit(pack,cells,take,cfg,cal);fitted2=fit(altered,cells,take,cfg,cal2);assert fitted==fitted2
    # CPU-only replay checks coefficients; original GPU training checks are saved per task.
    completes=list((OUT/'lstm').glob('*/*/*/complete.json'));assert len(completes)==70
    assert all(read(p)['reload_exact'] for p in completes)
    checks=list((OUT/'lstm').glob('*/*/576/learning_check.json'));assert len(checks)==10
    assert all(read(p)['after']<read(p)['before'] and read(p)['future_prefix'] for p in checks)
    for file in (OUT/'submissions').glob('*.csv'):
        tab=pd.read_csv(file);assert tab.shape==(289,31) and tab.columns.tolist()==['timestamp',*d.columns]
        assert pd.DatetimeIndex(pd.to_datetime(tab.timestamp)).equals(d.timestamps[1728:])
        assert np.isfinite(tab[d.columns].to_numpy()).all() and tab[d.columns].min().min()>=0
    extra_predictions={}
    for branch in ['frozen_champions','anchored_gates']:
        frozen=OUT/branch
        if not (frozen/'gate_screen.json').exists():continue
        frozen_screen=read(frozen/'gate_screen.json');assert frozen_screen['complete'];frozen_predictions=0
        if branch=='frozen_champions':assert frozen_screen['post_selection'] and not frozen_screen['promotable']
        fa={}
        for o in ALL:
            source=frozen/f'prepared/{o}.npz' if branch=='frozen_champions' else OUT/f'prepared/{o}.npz'
            with np.load(source) as f:fa[o]={k:f[k] for k in f.files}
        for row in frozen_screen['rows']:
            if branch=='frozen_champions':assert not row['promoted']
            outputs={m:{} for m in ['direct','guarded']}
            for rec in row['records']:
                o=rec['origin'];a=fa[o];dd=np.zeros_like(a['b']);gg=dd.copy()
                if not rec.get('fallback'):
                    assert rec['last_label']<o
                    for model in read(frozen/f'gates/{row["name"]}/models_{o}.json'):
                        cells=np.arange(30)%5==model['group'];dd[:,cells]=predict_delta(a,cells,model)
                        if model['guard_accepted']:gg[:,cells]=dd[:,cells]
                    dd[~support(o)]=0;gg[~support(o)]=0
                for mode,delta in [('direct',dd),('guarded',gg)]:
                    p=np.load(frozen/f'gates/{row["name"]}/{mode}/prediction_{o}.npy')
                    np.testing.assert_allclose(p,a['b']+delta,rtol=1e-12,atol=1e-7)
                    assert np.isfinite(p).all() and p.min()>=0
                    outputs[mode][o]=p;frozen_predictions+=1
            for mode in outputs:same_result(assess(d,fa,outputs[mode]),row[mode])
        extra_predictions[branch]=frozen_predictions
    write(OUT/'verification.json',dict(gate_predictions_replayed=predictions,full_gates_replayed=models_checked,max_replay_difference=maxdiff,
        specialist_training_runs=70,checkpoints_reloaded_during_training=140,learning_checks=10,additional_predictions_replayed=extra_predictions,
        causal_source_selection=True,exact_risk_and_gradient=True,ordered_probability_tail_gradient=True,new_layer_future_label_isolation=True,new_layer_target_cell_isolation=True,
        optimizer_fallbacks=optimizer_failures,classifier_nonconvergence=classifier_failures,scope='Frozen upstream inputs; no full old-pipeline independent refit audit',
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,source=sha(__file__)))
    print('VERIFIED27',predictions,models_checked,'optimizer_fallbacks',optimizer_failures,flush=True)

if __name__=='__main__':main()
