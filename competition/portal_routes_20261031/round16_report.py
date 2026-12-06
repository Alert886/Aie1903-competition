"""Replay, verify five-metric fitting and export only qualified candidates."""
from round16_grid273 import *
from round16_support import supported_times
import copy,platform,importlib.metadata

def main():
    d=Data();aa={o:load(o) for o in ALL};screen=read(OUT/'screen.json');assert screen['complete'];rows=[];count=0
    for row in screen['rows']:
        assert row['source']==sha(ROOT/'round16_grid273.py')
        ps={}
        for rec in row['records']:
            o=rec['origin'];a=aa[o]
            if rec.get('fit') is False:p=a['b'].copy()
            else:
                beta=np.array(rec['beta']);assert abs(beta).sum()<=.500001 and abs(beta).max()<=.100001 and rec['last_label']<o
                if rec['accepted']:assert max(rec['fit_ratios'][:5])<=1.000001
                else:np.testing.assert_array_equal(beta,0)
                delta=basis(d,o,a,row['mode'])@beta;delta[rec['support']:]=0;p=np.maximum(a['b']+delta,1)
            assert p.shape==(289,273) and np.isfinite(p).all() and (p>=1).all()
            np.testing.assert_allclose(p,np.load(OUT/'runs'/row['name']/f'prediction_{o}.npy'),rtol=1e-12,atol=1e-8);ps[o]=p;count+=1
        check=assess(ps,aa)
        for key in ['scores','reference_scores']:
            np.testing.assert_allclose([[s[k] for k in KEYS] for s in check[key]],[[s[k] for k in KEYS] for s in row[key]],rtol=1e-12,atol=1e-9)
        assert check['qualifies']==row['qualifies'] and check['all_five']==row['all_five'] and check['stable']==row['stable']
        rows.append(dict(branch='runs',name=row['name'],mode=row['mode'],objective=row['objective'],penalty=row['penalty'],**check))
    for row in read(OUT/'support.json')['rows']:
        assert row['source']==sha(ROOT/'round16_support.py');ps={}
        for o,a in aa.items():
            parent=np.load(OUT/'runs'/row['parent']/f'prediction_{o}.npy')
            p=np.where(supported_times(o)[:,None],parent,a['b'])
            np.testing.assert_array_equal(p,np.load(OUT/'support'/row['name']/f'prediction_{o}.npy'));ps[o]=p;count+=1
        check=assess(ps,aa)
        for key in ['scores','reference_scores']:
            np.testing.assert_allclose([[s[k] for k in KEYS] for s in check[key]],[[s[k] for k in KEYS] for s in row[key]],rtol=1e-12,atol=1e-9)
        assert check['qualifies']==row['qualifies'] and check['all_five']==row['all_five'] and check['stable']==row['stable']
        rows.append(dict(branch='support',name=row['name'],parent=row['parent'],mode=row['mode'],objective=row['objective'],penalty=row['penalty'],**check))
    # Future values cannot affect a feature, training sample, or refit at 1008.
    o=1008;changed=copy.deepcopy(d);changed.values[o:]=1e12
    for mode in ['state','regime']:
        zz={s:basis(d,s,aa[s],mode) for s in ALL};z2={s:basis(changed,s,aa[s],mode) for s in ALL if s<=o}
        for s in z2:np.testing.assert_array_equal(zz[s],z2[s])
        p1=mature(d,aa,zz,o);p2=mature(changed,aa,z2,o)
        for k in p1:np.testing.assert_array_equal(p1[k],p2[k])
        if mode=='state':np.testing.assert_array_equal(fit(p1,.01,'pooled')[0],fit(p2,.01,'pooled')[0])
    # Compare floor-aware fitting against the ordinary official-metric helper.
    y=d.values[o:o+289];b=aa[o]['b'];z=basis(d,o,aa[o],'state');beta=np.full(z.shape[-1],.003);beta[0]=-.04
    fn=metric_function(y,b,z,np.ones(289));v,j=fn(beta);p=np.maximum(b+z@beta,1)
    np.testing.assert_allclose(v,[metrics(y,p)[k]/metrics(y,b)[k] for k in KEYS],rtol=1e-12)
    for k in [0,3,7,13]:
        e=np.eye(len(beta))[k]*1e-6;np.testing.assert_allclose((fn(beta+e)[0]-fn(beta-e)[0])/2e-6,j[:,k],rtol=1e-4,atol=1e-7)
    assert (b+z@beta<1).any(), 'floor check must exercise clipped predictions'
    # Positivity of actual data underlying the scoring weights is verified.
    assert d.values[d.values>0].min()>=1
    eligible=[r for r in rows if r['qualifies'] and min(r['comparison']['metric_gains'].values())>=-.2]
    selected=max(eligible,key=lambda r:(r['all_five'],r['stable'],min(r['comparison']['metric_gains'].values()),r['comparison']['gain_percent'])) if eligible else None
    export=None
    if selected:
        p=np.load(OUT/selected['branch']/selected['name']/'prediction_1728.npy');folder=OUT/'submissions';folder.mkdir(exist_ok=True);target=folder/'grid273_FULL_FUSION_ROUND16.csv';csv(d,p,target)
        f=pd.read_csv(target);assert f.shape==(289,274) and f.columns.tolist()==['timestamp',*d.columns]
        assert f.timestamp.tolist()==d.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist();np.testing.assert_allclose(f[d.columns],p,rtol=1e-12,atol=1e-8)
        export=dict(file=target.name,sha256=sha(target),different_from_reference=not np.array_equal(p,aa[1728]['b']))
    write(OUT/'comparison.json',dict(rows=rows,qualified=[r['name'] for r in eligible],selected=selected,export=export,official_submission=False,exposed_history=True))
    write(OUT/'verification.json',dict(experiments=len(rows),arrays_replayed=count,all_predictions_replayed=True,future_feature_and_training_invariance=True,
        deterministic_refit_invariance=True,floor_aware_metrics_and_gradient_checked=True,csv_verified=export is not None,
        data=d.fingerprint,dependencies=dict(python=platform.python_version(),**{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy']}),source={p.name:sha(p) for p in ROOT.glob('round16_*.py')}))
    print('ROUND16',len(rows),'qualified',len(eligible),'selected',selected['name'] if selected else None,export,flush=True)

if __name__=='__main__':main()
