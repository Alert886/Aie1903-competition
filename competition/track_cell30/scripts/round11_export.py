"""Freeze/replay Cell30 balanced candidate; validate new fitting boundaries."""
from round11_cell30 import *
from round11_shape import shape_delta
from round05_expected_risk import expected_risk
from round05_fusion import checks as metric_checks

def main():
    d=Data();aa={o:load(o) for o in ALL};rows=[r for branch in ['fixed','residual','learned','shape','combined'] for r in read(OUT/branch/'result.json')['rows']]
    path=OUT/'frozen_selection.json'
    if path.exists():frozen=read(path);selected=next(r for r in rows if r['name']==frozen['name'])
    else:
        refs=[evaluate(d,o,aa[o]['b']) for o in ORIGINS]
        eligible=[r for r in rows if r['all_five'] and all(np.mean([s[k] for s in r['scores']])<np.mean([s[k] for s in refs]) for k in KEYS)]
        selected=max(eligible,key=lambda r:r['comparison']['gain_percent'])
        frozen=dict(name=selected['name'],weights=selected['weights'],sources=selected['sources'],data=d.fingerprint,
            baseline='Round06 Cell30 full fusion',exposed_history=True,official_submission=False,selection='highest equal-five-risk improvement with BOTH five raw metric means AND five normalized ratio means improved, majority folds, 2% guard')
        write(path,frozen)
    assert frozen['data']==d.fingerprint
    assert frozen['sources']==['learned/frequency_mean_0.001_1.0','shape/risk_toto_0.1','shape/gaussian_1_0.5','shape/median_3_0.5']
    records={r['origin']:r for r in read(OUT/frozen['sources'][0]/'result.json')['records']}
    risks={r['origin']:r for r in read(OUT/'shape/result.json')['records'] if r['expert']=='toto'}
    manifest=read(OUT/'inputs.json');ps={};replays=[]
    for o,a in aa.items():
        b=a['b'];record=records[o]
        if o==576:gate=b.copy()
        else:
            beta=np.array(record['beta']);assert record['last_label']<o and beta.min()>=-1e-8 and beta.sum()<=.500001
            delta=directions(a,'frequency')[0]@beta;delta[record['support']:]=0;gate=b+delta
        source=next(r for r in manifest['records'] if r['origin']==o)['sources']['toto_quantiles'];p=ROOT.parent/source['path'];assert sha(p)==source['sha256']
        risk=risks[o];assert risk['last_label']<o
        expert,_=expected_risk(np.load(p),risk['scales'],risk['frequencies'])
        components=[gate,b+.1*np.clip(expert-b,-.25*b,.25*b),b+.5*shape_delta(a,'gaussian',1),b+.5*shape_delta(a,'median',3)]
        for name,pred in zip(frozen['sources'],components):np.testing.assert_allclose(pred,np.load(OUT/name/f'prediction_{o}.npy'),rtol=1e-12,atol=1e-8)
        ps[o]=b+np.stack([p-b for p in components],-1)@np.array(frozen['weights'])
        np.testing.assert_allclose(ps[o],np.load(OUT/frozen['name']/f'prediction_{o}.npy'),rtol=1e-12,atol=1e-8)
        replays.append(dict(origin=o,replay=True,last_gate_label=record.get('last_label')))
    checked=assess(ps);assert checked['all_five']
    refs=[evaluate(d,o,aa[o]['b']) for o in ORIGINS];scores=checked['scores']
    leave=[dict(omitted=o,comparison=compare([s for i,s in enumerate(scores) if i!=j],[s for i,s in enumerate(refs) if i!=j])) for j,o in enumerate(ORIGINS)]
    metric_checks()
    zz={o:directions(a,'frequency')[0] for o,a in aa.items()};changed=Data();changed.values[864:]=1e12
    original=mature(d,aa,zz,864);altered=mature(changed,aa,zz,864)
    for x,y in zip(original,altered):np.testing.assert_array_equal(x,y)
    beta,_=fit(*original,'mean',.001);other,_=fit(*altered,'mean',.001);np.testing.assert_array_equal(beta,other)
    np.testing.assert_allclose(beta,records[864]['beta'],rtol=1e-10,atol=1e-10)
    # All saved base components must exactly predate their forecast origin;
    # old experts' training validation is inherited, not rerun here.
    target=OUT/'submissions/cell30_FULL_FUSION_ROUND11.csv';target.parent.mkdir(exist_ok=True)
    csv(d,ps[1728],target);frame=pd.read_csv(target);assert frame.shape==(289,31) and frame.columns.tolist()==['timestamp',*d.columns]
    assert pd.DatetimeIndex(pd.to_datetime(frame.timestamp)).equals(d.timestamps[1728:])
    v=frame[d.columns].to_numpy();assert np.isfinite(v).all() and (v>=0).all();np.testing.assert_allclose(v,ps[1728],rtol=1e-12,atol=1e-8)
    selected_dir=OUT/'selected';selected_dir.mkdir(exist_ok=True)
    for o,p in ps.items():np.save(selected_dir/f'prediction_{o}.npy',p)
    write(OUT/'export.json',dict(file=target.name,sha256=sha(target),**checked,reference_scores=refs,
        mean_metrics={k:float(np.mean([r[k] for r in scores])) for k in KEYS},reference_means={k:float(np.mean([r[k] for r in refs])) for k in KEYS},
        replays=replays,leave_one_origin_out=leave,csv_validation=True,new_gate_future_invariance=True,metric_gradient_check=True,
        data=d.fingerprint,source=sha(__file__),exposed_history=True,official_score=None,
        candidates=len(rows),final_mean_relative_change_percent=float(np.mean(abs(ps[1728]-aa[1728]['b'])/(aa[1728]['b']+1))*100)))
    print('EXPORT11',target.name,checked['comparison'],flush=True)

if __name__=='__main__':main()
