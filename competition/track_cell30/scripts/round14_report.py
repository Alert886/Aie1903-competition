"""Replay dense calibration, transferred corrections and full-error gate."""
from round14_dense import *
from round14_full_gate import inputs,pack_for
import copy,platform,importlib.metadata

def verify_comparison(actual,expected):
    for field in ['scores','reference_scores']:
        np.testing.assert_allclose([[s[k] for k in KEYS] for s in actual[field]],
                                   [[s[k] for k in KEYS] for s in expected[field]],rtol=1e-12,atol=1e-9)
    assert actual['qualifies']==expected['qualifies'] and actual['raw_metric_wins']==expected['raw_metric_wins']
    np.testing.assert_allclose(list(actual['comparison']['metric_gains'].values()),
                               list(expected['comparison']['metric_gains'].values()),rtol=0,atol=1e-9)

def replay_prediction(a,z,rec,reference):
    if rec.get('fit') is False:return a[reference].copy()
    o=rec['origin'];beta=np.array(rec['beta'])
    assert rec['last_label']<o and np.abs(beta).sum()<=.500001 and np.abs(beta).max()<=.250001
    delta=z@beta;delta[rec['support']:]=0
    p=a[reference]+delta
    assert np.isfinite(p).all() and (p>=0).all()
    return p

def main():
    d=Data();aa={o:load(o) for o in ALL};dense=read(OUT/'screen.json')['rows'];trans=read(OUT/'transfer.json')['rows'];full=read(OUT/'full_gate.json')['rows']
    arrays=0
    for r in dense:
        ps={}
        for rec in r['records']:
            o=rec['origin'];p=replay_prediction(aa[o],basis(d,o,aa[o],r['mode']),rec,'b')
            np.testing.assert_allclose(p,np.load(OUT/'runs'/r['name']/f'prediction_{o}.npy'),rtol=1e-12,atol=1e-8);ps[o]=p;arrays+=1
        for key,origins in [('dense',EVAL),('extra',EXTRA),('old',OLD)]:verify_comparison(compare_predictions(ps,origins),r[key])
    fa,fz=inputs()
    for branch,rows in [('transfer',trans),('full_gate',full)]:
        for r in rows:
            ps={};records={i['origin']:i for i in r.get('records',[])}
            for o in OLD+[1728]:
                if branch=='transfer':
                    delta=np.load(OUT/'runs'/r['parent']/f'prediction_{o}.npy')-aa[o]['b']
                    p=aa[o]['full']+r['amount']*np.clip(delta,-.05*aa[o]['full'],.05*aa[o]['full'])
                else:p=replay_prediction(fa[o],fz[o],records[o],'full')
                assert np.isfinite(p).all() and (p>=0).all()
                np.testing.assert_allclose(p,np.load(OUT/branch/r['name']/f'prediction_{o}.npy'),rtol=1e-12,atol=1e-8);ps[o]=p;arrays+=1
            actual=compare_predictions(ps,OLD,True);verify_comparison(actual,r)
            leave=[compare([s for j,s in enumerate(actual['scores']) if j!=i],[s for j,s in enumerate(actual['reference_scores']) if j!=i]) for i in range(len(OLD))]
            assert r['stable']==all(c['gain_percent']>0 and c['metric_wins']>=4 for c in leave)
    # The new calibration layer must ignore all values at/after the origin.
    o=1008;changed=copy.deepcopy(d);changed.values[o:]=1e12
    for mode in ['shared','load']:
        z={s:basis(d,s,a,mode) for s,a in aa.items()};z2={s:basis(changed,s,a,mode) for s,a in aa.items()}
        for s in ALL:np.testing.assert_array_equal(z[s],z2[s])
        p1=mature(d,aa,z,o);p2=mature(changed,aa,z2,o)
        for k in p1:np.testing.assert_array_equal(p1[k],p2[k])
        np.testing.assert_array_equal(fit(p1,.01)[0],fit(p2,.01)[0])
    p1=pack_for(d,fa,fz,o);p2=pack_for(changed,fa,fz,o)
    for k in p1:np.testing.assert_array_equal(p1[k],p2[k])
    np.testing.assert_array_equal(fit(p1,.01)[0],fit(p2,.01)[0])
    # Independently check normalization/gradient on a complete fold.
    y=d.values[o:o+289];b=aa[o]['b'];z=basis(d,o,aa[o],'shared');beta=np.full(z.shape[-1],.013)
    fun=metric_function(y,b,z,np.ones(289));v,g=fun(beta)
    np.testing.assert_allclose(v,[metrics(y,b+z@beta)[k]/metrics(y,b)[k] for k in KEYS],rtol=1e-12)
    for j in range(len(beta)):
        e=np.eye(len(beta))[j]*1e-6
        np.testing.assert_allclose((fun(beta+e)[0]-fun(beta-e)[0])/2e-6,g[:,j],rtol=1e-4,atol=1e-7)
    # Diagnose only on historical labels. These masks never enter prediction.
    yy=np.stack([d.values[o:o+289] for o in OLD]);bb=np.stack([aa[o]['full'] for o in OLD]);pool=np.stack([aa[o]['b'] for o in OLD])
    ee=bb-yy;diag=[]
    masks=[('actual_below_3e5',yy<3e5),('actual_3e5_to_1e6',(yy>=3e5)&(yy<1e6)),('actual_ge_1e6',yy>=1e6),
           ('predicted_below_3e5',bb<3e5),('predicted_3e5_to_1e6',(bb>=3e5)&(bb<1e6)),('predicted_ge_1e6',bb>=1e6)]
    lead=np.broadcast_to(np.arange(289)[None,:,None],yy.shape)
    masks += [(f'lead_{lo}_{hi}',(lead>=lo)&(lead<hi)) for lo,hi in [(0,96),(96,192),(192,289)]]
    for name,mask in masks:
        error=ee[mask];target=yy[mask]
        diag.append(dict(group=name,count=int(mask.sum()),count_percent=float(mask.mean()*100),
                    squared_error_share_percent=float((ee[mask]**2).sum()/(ee**2).sum()*100),
                    mae=float(np.abs(error).mean()),rmse=float(np.sqrt((error**2).mean())),
                    signed_bias=float(error.mean()),target_mean=float(target.mean())))
    pool_comparison=compare([evaluate(d,o,aa[o]['full']) for o in OLD],[evaluate(d,o,aa[o]['b']) for o in OLD])
    qualified=[r['name'] for r in trans+full if r['qualifies'] and r['stable']]
    summary=dict(dense_configs=len(dense),direct_transfers=len(trans),full_gate_configs=len(full),
        arrays_replayed=arrays,all_predictions_replayed=True,new_layer_future_invariant=True,
        metrics_and_gradients_checked=True,qualified_full_fusion=qualified,
        recommendation='keep_previous_candidates' if not qualified else qualified,
        official_submission=False,exposed_overlapping_history=True,
        dependencies=dict(python=platform.python_version(),**{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy']}),
        data=d.fingerprint,diagnostic_groups=diag,full_vs_three_view_pool=pool_comparison,
        source={name:sha(ROOT/name) for name in ['round14_dense.py','round14_full_gate.py','round14_report.py']})
    write(OUT/'verification.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
