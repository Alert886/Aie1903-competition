"""Replay one previously archived recipe, without tuning or changing its phase."""
from pathlib import Path
import sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
CLONE=Path('C:/Users/poror/.cache/aie1903-github-share-20261013/competition')
OLD=CLONE/'model_round_20261024'
sys.path.insert(0,str(P/'mechanism_round_20261020'))
import evaluation as ev
NAME='matched__seasonal__soft_peak_high__log1p__a0.08__cal0.999'

def source_paths():
    return [OLD/n for n in ['matched_residual_fuse.py','experts_base.py','round_common.py','export_candidate.py',
      'runs/matched_residual/frozen.json','runs/matched_residual/fuse_dev.json','runs/round_conclusion.json',
      f'runs/final/{NAME}/candidate_official.csv',f'runs/final/{NAME}/meta.json','runs/matched_base/candidate_official.csv']]

def register():
    old=ev.read(OLD/'runs/matched_residual/frozen.json')['selected']
    assert len(old)==1
    recipe=old[0]
    assert [recipe[k] for k in ['name','expert','gate','space','alpha','cal']]==[NAME,'seasonal','soft_peak_high','log1p',.08,.999]
    ev.verify_baseline();data=ev.Data()
    assert ev.sha(OLD/'runs/matched_base/candidate_official.csv')==ev.sha(ev.BASE/'candidate_official.csv')=='43711dc459e0a6ce88a0d4bc5040ad003f4ea8565349f1822056c323538a8d6b'
    ev.write(ROOT/'registration.json',dict(created_unix=time.time(),recipe={k:recipe[k] for k in ['name','expert','gate','space','alpha','cal']},
      original_sources={p.relative_to(CLONE).as_posix():ev.sha(p) for p in source_paths()},source_sha256=ev.sha(__file__),
      data=data.fingerprint,baseline_registration_sha256=ev.sha(P/'mechanism_round_20261020/baseline_registration.json'),
      baseline_predictions={str(o):ev.sha(ev.BASE/f'{o}.npy') for o in ev.ALL+[1728]},
      scope='Single archived recipe; no search or coefficient refit. Independently replay all6 and formal against current matched baseline.',
      history_exposed=True,blind=False,legacy_clock_offset='index0 is actual23:00; legacy 10/19 peaks correspond to actual09/18; phase preserved',
      baseline_evidence_limit='Archived historical .npy files absent in clone. Formal baseline hash exact; reconstruct against registered current historical baseline and compare archived scores. Cannot claim archived historical arrays byte-identical without those files.'))

def seasonal(history,o):
    assert len(history)==o
    logs=np.log(history)
    out=np.empty((289,217))
    for h in range(289):
        # Separate modular construction, equivalent to legacy's descending index series.
        idx=np.flatnonzero(np.arange(o)%288==(o+h)%288)
        assert len(idx) and idx.max()<o
        out[h]=np.exp(logs[idx[::-1]].mean(0))
    assert np.array_equal(out[0],out[288])
    return out

def predict(values,o,g):
    s=seasonal(values[:o],o)
    hour=((o+np.arange(289))%288)*5/60.
    peak=np.exp(-.5*((hour-10)/2.5)**2)+np.exp(-.5*((hour-19)/2.5)**2)
    peak=np.clip(peak/max(peak.max(),1e-12),0,1)
    levels=g.mean(1);gate=peak*(levels>=np.median(levels))
    p=np.maximum(np.expm1(np.log1p(g)+.08*gate[:,None]*(np.log1p(np.maximum(s,0))-np.log1p(g))),0)*.999
    assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
    return p

def metrics(y,p):
    e=abs(p-y);r=e/y
    return np.array([e.mean(),np.sqrt(np.sum(e*e)/e.size),100*r.mean(),100*r[y>=300000].mean(),100*r[y>=1000000].mean()])

def audit():
    reg=ev.read(ROOT/'registration.json');assert ev.sha(__file__)==reg['source_sha256']
    assert ev.Data().fingerprint==reg['data']
    for n,h in reg['original_sources'].items():assert ev.sha(CLONE/n)==h
    for n,h in reg['baseline_predictions'].items():assert ev.sha(ev.BASE/f'{n}.npy')==h
    data=ev.Data();a=data.values;preds={};checks=[];paths={}
    for o in ev.ALL+[1728]:
        g=ev.load(ev.BASE/f'{o}.npy');p=predict(a,o,g)
        altered=a.copy();altered[o:]=np.e**20
        assert np.array_equal(p,predict(altered,o,g)) and np.array_equal(p,predict(a[:o],o,g))
        # Reconstruct expert separately using exact legacy descending lag expression.
        expert=[]
        for h in range(289):
            ii=np.arange(o+h-288,-1,-288);ii=ii[ii<o]
            expert.append(np.exp(np.log(a[ii]).mean(0)))
        np.testing.assert_array_equal(np.array(expert),seasonal(a[:o],o))
        path=ROOT/f'runs/{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists();np.save(path,p)
        preds[o]=p;paths[str(o)]=dict(path=path.relative_to(P).as_posix(),sha256=ev.sha(path))
        checks.append(dict(origin=o,prefix_mutation_exact=True,truncated_prefix_exact=True,seasonal_lag289_safe=True))
    reports={part:ev.evaluate(preds,origins) for part,origins in [('development',ev.DEV),('confirmation',ev.CONF),('all',ev.ALL)]}
    old=ev.read(OLD/'runs/matched_residual/frozen.json')['selected'][0]
    for part,legacy in [('development','dev'),('confirmation','confirm'),('all','all_six')]:
        rr=np.array([metrics(a[o:o+289],preds[o])/metrics(a[o:o+289],ev.load(ev.BASE/f'{o}.npy')) for o in ([*ev.DEV] if part=='development' else ([*ev.CONF] if part=='confirmation' else [*ev.ALL]))])
        np.testing.assert_allclose(rr,reports[part]['ratios'],rtol=0,atol=1e-12)
        assert abs(reports[part]['mean_gain_percent']-old[legacy]['mean_gain_percent'])<1e-10
        for k in ev.KEYS:assert abs(reports[part]['metric_gain_percent'][k]-old[legacy]['metric_gain_percent'][k])<1e-10
    csv=ROOT/'runs/candidate_official.csv'
    base=pd.read_csv(ev.BASE/'candidate_official.csv');assert base.shape==(289,218) and base.columns.tolist()[1:]==list(data.columns)
    frame=base.copy();frame.loc[:,data.columns]=preds[1728]
    assert not csv.exists();frame.to_csv(csv,index=False)
    loaded=pd.read_csv(csv);archived=pd.read_csv(OLD/f'runs/final/{NAME}/candidate_official.csv')
    np.testing.assert_allclose(loaded.iloc[:,1:].to_numpy(),preds[1728],rtol=1e-14,atol=1e-7)
    np.testing.assert_allclose(loaded.iloc[:,1:].to_numpy(),archived.iloc[:,1:].to_numpy(),rtol=1e-14,atol=1e-7)
    assert loaded.columns.tolist()==archived.columns.tolist()==base.columns.tolist()
    assert loaded.iloc[:,0].equals(base.iloc[:,0]) and loaded.iloc[:,0].equals(archived.iloc[:,0])
    assert pd.to_datetime(loaded.iloc[0,0])==pd.Timestamp('2024-12-06 23:00')
    target=ev.evaluate(preds,ev.ALL,ev.TARGET)
    ev.verify_baseline()
    ev.write(ROOT/'audit_result.json',dict(passed=True,recipe=reg['recipe'],current=reports,target=target,
      qualifies=bool(reports['all']['eligible']),selected_new_research=False,historical_recipe_recovery=True,
      checks=checks,metrics_independently_recomputed=True,archived_scores_reproduced=True,phase_preserved=True,
      baseline_historical_byte_identity_to_legacy='unverifiable: archived arrays absent',
      formal_csv_matches_legacy_values=True,official_csv=dict(path=csv.relative_to(P).as_posix(),sha256=ev.sha(csv),legacy_sha256=ev.sha(OLD/f'runs/final/{NAME}/candidate_official.csv')),
      predictions=paths,registration_sha256=ev.sha(ROOT/'registration.json'),blind=False,
      scope='No fit/search; previous historical candidate reconstructed; all6 inspected as audit, not a new confirmation discovery. Goal anchor remains matched baseline.'))
    print('LEGACY24_AUDIT_PASS',reports['all']['mean_gain_percent'],reports['all']['metric_wins'],reports['all']['fold_wins'],reports['all']['worst_single_deterioration_percent'],target['mean_gain_percent'],flush=True)

if __name__=='__main__':globals()[sys.argv[1]]()
