"""Independent metric/CSV/rebuild audit; never refits or reselects candidates."""
import csv,sys,subprocess
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import refine as g
import predict_frozen as replay
def record(p):return dict(path=p.relative_to(g.PROJECT).as_posix(),sha256=g.c.sha(p),bytes=p.stat().st_size)
def metrics(y,p):
    a=abs(p-y);pct=100*a/y
    return np.array([np.mean(a),np.sqrt(np.mean((p-y)**2)),np.mean(pct),np.mean(pct[y>=300000]),np.mean(pct[y>=1000000])])
def audit_report(pred,origins,base,stored,data):
    ratios=[]
    for o,row in zip(origins,stored['folds']):
        y=data.values[o:o+289];m=metrics(y,pred[o]);b=metrics(y,np.load(base/f'{o}.npy',allow_pickle=False));r=m/b
        assert o==row['origin'];assert np.allclose(r,row['ratios'],rtol=0,atol=2e-13)
        assert np.allclose(m,[g.c.metrics(y,pred[o])[k] for k in g.c.METRICS],rtol=1e-12,atol=1e-10)
        ratios.append(r)
    ratios=np.array(ratios);mean=100*(1-ratios.mean());gains=100*(1-ratios.mean(0))
    assert abs(mean-stored['mean_gain_percent'])<1e-10
    assert np.allclose(gains,list(stored['metric_gain_percent'].values()),rtol=0,atol=1e-10)
    return dict(mean_gain_percent=float(mean),metric_gain_percent=dict(zip(g.c.METRICS,gains.tolist())),
        fold_mean_gain_percent={str(o):float(100*(1-r.mean())) for o,r in zip(origins,ratios)},
        metric_wins=int((ratios.mean(0)<1-g.TOL).sum()),fold_wins=int((ratios.mean(1)<1-g.TOL).sum()),
        worst_single_deterioration_percent=float(max(0,100*(ratios.max()-1))))
def main():
    frozen=g.frozen();conf=g.read(g.ROOT/'runs/confirmation.json');binding=g.read(g.ROOT/'runs/confirmation_binding.json');data=g.c.Data()
    assert conf['frozen_sha256']==binding['frozen_sha256']==g.c.sha(g.ROOT/'runs/frozen.json')
    for path,h in binding['input_sha256'].items():assert g.c.sha(g.PROJECT/path)==h
    inputs={}
    for o in g.c.ALL+[1728]:
        p=g.TOTO/'runs_v2/forecasts/raw_joint_c576'/f'{o}.npy'
        inputs[str(o)]=dict(baseline=record(g.c.BASE/f'{o}.npy'),toto=record(p),metadata=record(p.with_suffix('.json')))
        assert g.read(p.with_suffix('.json'))['prefix_mutation']
    sources=[g.ROOT/'predict_frozen.py',g.ROOT/'runs/frozen.json',g.ROOT/'protocol.json',g.ROOT/'refine.py',g.TOTO/'protocol_v2.json']
    manifest=dict(schema=1,default_candidate=frozen['selected'][0]['name'],inputs=inputs,
        candidates={r['name']:dict(structure=r['recipe']['structure'],coefficients=r['recipe']['coefficients'],predictions=r['predictions'],official_csv=r['official_csv']) for r in conf['candidates']},
        source_sha256={p.relative_to(g.PROJECT).as_posix():g.c.sha(p) for p in sources},timeline_start=str(data.timestamps[0]),columns=data.columns,
        quantiles_used=[.1,.5,.9],horizon=289,frequency_minutes=5,requires_numpy=True,requires_torch=False,requires_training_CSV=False,requires_search_cache=False,
        reference='oldtarget accuracy_seed_next objective equal_average',published_default_changed=False,post_confirmation_exploration=True,independent_blind_validation=False)
    g.write(g.ROOT/'replay_manifest.json',manifest);bound=replay.load_manifest();audit=[]
    for row in conf['candidates']:
        pred={};rebuild=[]
        for o in g.c.ALL+[1728]:
            p,ts,cols,err=replay.rebuild(o,row['name'],bound);pred[o]=p
            assert ts==data.timestamps[o:o+289].strftime('%Y-%m-%d %H:%M:%S').tolist()
            rebuild.append(dict(origin=o,float64_max_error=err,first_timestamp=ts[0],step289_timestamp=ts[-1]))
        summaries={}
        for reference,base in [('target',g.c.BASE),('published',g.PUBLISHED)]:
            summaries[reference]={group:audit_report(pred,origins,base,row[reference][group],data) for group,origins in [('development',g.c.DEV),('confirmation',g.c.CONF),('all',g.c.ALL)]}
        csvpath=g.PROJECT/row['official_csv']['path'];assert g.c.sha(csvpath)==row['official_csv']['sha256']
        with csvpath.open(encoding='utf-8',newline='') as f:rows=list(csv.reader(f))
        assert rows[0]==['timestamp',*data.columns] and len(rows)==290 and all(len(r)==218 for r in rows)
        assert [r[0] for r in rows[1:]]==data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
        csvvalues=np.array([r[1:] for r in rows[1:]],dtype=float);assert np.allclose(csvvalues,pred[1728],rtol=0,atol=1e-7)
        dest=g.ROOT/'runs/replay_check'/row['name']/'candidate_official.csv'
        if not dest.exists():subprocess.run([sys.executable,str(g.ROOT/'predict_frozen.py'),'--origin','1728','--candidate',row['name'],'--output',str(dest)],check=True)
        assert g.c.sha(dest)==g.c.sha(csvpath)
        refused=subprocess.run([sys.executable,str(g.ROOT/'predict_frozen.py'),'--origin','1728','--candidate',row['name'],'--output',str(dest)],capture_output=True,text=True)
        assert refused.returncode!=0 and g.c.sha(dest)==g.c.sha(csvpath)
        audit.append(dict(name=row['name'],rebuild=rebuild,independent=summaries,official_csv_byte_exact=True,official_shape=[289,218],existing_output_refused_without_change=True))
    # Recompute all DEV candidates and controls from saved arrays without refitting.
    dev=g.read(g.ROOT/'runs/development.json');devchecks=[]
    for row in dev['candidates']+dev['controls']:
        pred={o:np.load(g.PROJECT/row['predictions'][str(o)]['path'],allow_pickle=False) for o in g.c.DEV}
        for o,p in pred.items():
            assert g.c.sha(g.PROJECT/row['predictions'][str(o)]['path'])==row['predictions'][str(o)]['sha256']
            assert np.allclose(p,g.predict(row,o),rtol=1e-12,atol=1e-7)
        audit_report(pred,g.c.DEV,g.c.BASE,row['target'],data);audit_report(pred,g.c.DEV,g.PUBLISHED,row['published'],data)
        devchecks.append(row['name'])
    g.write(g.ROOT/'runs/independent_audit.json',dict(passed=True,candidates=audit,all24_DEV_recomputed=devchecks,
        replay_manifest_sha256=g.c.sha(g.ROOT/'replay_manifest.json'),confirmation_sha256=g.c.sha(g.ROOT/'runs/confirmation.json'),
        source_sha256={p.relative_to(g.PROJECT).as_posix():g.c.sha(p) for p in [Path(__file__),*sources]},
        future_isolation='Gate/replay accepts only frozen baseline and Toto forecast arrays. No training or future labels in prediction interface. Upstream Toto metadata records actual prefix mutation pass; this audit verifies its source/array hash, does not rerun foundation inference.',
        step289='All289 native outputs used directly. Timestamp origin+288, no seasonal lag or future label indexing.',
        conditional_regime_not_proven_better_than_uniform=True,post_confirmation_exploration=True,independent_blind_validation=False))
    print('AUDIT_PASS',len(audit),'candidates;',len(devchecks),'DEVfits',flush=True)
if __name__=='__main__':main()
