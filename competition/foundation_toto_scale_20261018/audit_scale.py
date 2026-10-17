"""Independent numerical audit of fixed Toto scale forecasts and fitted results."""
from pathlib import Path
import sys,csv
sys.dont_write_bytecode=True
import numpy as np
import fit_scale as f
def own_metrics(y,p):
    a=abs(y-p);pct=100*a/y
    return np.array([a.mean(),np.sqrt(np.mean((y-p)**2)),pct.mean(),pct[y>=300000].mean(),pct[y>=1000000].mean()])
def report_check(pred,origins,reference,saved,data):
    ratios=[]
    for o,row in zip(origins,saved['folds']):
        assert row['origin']==o;y=data.values[o:o+289]
        measured=own_metrics(y,pred[o]);assert np.allclose(measured,[f.c.metrics(y,pred[o])[k] for k in f.c.METRICS],rtol=1e-12,atol=1e-10)
        ratio=measured/own_metrics(y,f.shared.array(reference,o));assert np.allclose(ratio,row['ratios'],rtol=0,atol=2e-13);ratios.append(ratio)
    ratios=np.array(ratios);assert abs(float(100*(1-ratios.mean()))-saved['mean_gain_percent'])<1e-10
    assert np.allclose(100*(1-ratios.mean(0)),list(saved['metric_gain_percent'].values()),rtol=0,atol=1e-10)
    assert int((ratios.mean(0)<1-f.TOL).sum())==saved['metric_wins']
    assert int((ratios.mean(1)<1-f.TOL).sum())==saved['fold_wins']
    return float(100*(1-ratios.mean()))
def main():
    frozen=f.frozen();data=f.c.Data();dev=f.read(f.ROOT/'runs/development.json');checks=[]
    for row in dev['candidates']+dev['controls']:
        pred={};error=0.
        for o in f.c.DEV:
            e=row['predictions'][str(o)];assert f.c.sha(f.PROJECT/e['path'])==e['sha256'];p=np.load(f.PROJECT/e['path'],allow_pickle=False)
            rebuilt=f.predict(row,o);error=max(error,float(abs(p-rebuilt).max()));assert np.allclose(p,rebuilt,rtol=1e-12,atol=1e-7);pred[o]=p
        for name,base in [('target',f.c.BASE),('published',f.G)]:report_check(pred,f.c.DEV,base,row[name],data)
        checks.append(dict(name=row['name'],max_rebuild_error=error,valid=row['valid'],eligible=row['eligible_for_freeze']))
    native=[]
    for o in f.c.DEV:
        y=data.values[o:o+289];small=f.median(f.SMALL,o);big=f.median(f.BIG,o,True);sm=own_metrics(y,small);bm=own_metrics(y,big)
        native.append(dict(origin=o,Toto1B_metrics=dict(zip(f.c.METRICS,sm.tolist())),Toto2p5B_metrics=dict(zip(f.c.METRICS,bm.tolist())),
            improvement_percent=dict(zip(f.c.METRICS,(100*(1-bm/sm)).tolist())),not_used_for_selection=True))
    confirmation=[]
    if frozen['selected']:
        conf=f.read(f.ROOT/'runs/confirmation.json');assert conf['frozen_sha256']==f.c.sha(f.ROOT/'runs/frozen.json')
        for row in conf['candidates']:
            pred={};allerrors=[]
            for o in f.c.ALL+[1728]:
                e=row['predictions'][str(o)];assert f.c.sha(f.PROJECT/e['path'])==e['sha256'];p=np.load(f.PROJECT/e['path'],allow_pickle=False);rebuilt=f.predict(row,o)
                error=float(abs(p-rebuilt).max());assert np.array_equal(p,rebuilt);pred[o]=p;allerrors.append(dict(origin=o,max_rebuild_error=error))
            for ref,base in [('target',f.c.BASE),('published',f.G)]:
                for group,origins in [('development',f.c.DEV),('confirmation',f.c.CONF),('all',f.c.ALL)]:report_check(pred,origins,base,row[ref][group],data)
            csvpath=f.PROJECT/row['official_csv']['path'];assert f.c.sha(csvpath)==row['official_csv']['sha256']
            with csvpath.open(encoding='utf-8',newline='') as fh:rows=list(csv.reader(fh))
            assert rows[0]==['timestamp',*data.columns] and len(rows)==290 and all(len(r)==218 for r in rows)
            assert [r[0] for r in rows[1:]]==data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
            assert np.allclose(np.array([r[1:] for r in rows[1:]],dtype=float),pred[1728],rtol=0,atol=1e-7)
            confirmation.append(dict(name=row['name'],all7_rebuild=allerrors,official_shape=[289,218],official_sha256=row['official_csv']['sha256']))
    result=dict(passed=True,all18_DEV=checks,selected=frozen['selected'] and [r['name'] for r in frozen['selected']] or [],confirmation=confirmation,
        native_DEV_scale_comparison=native,source_registration_sha256=f.c.sha(f.ROOT/'source_registration.json'),protocol_sha256=f.c.sha(f.ROOT/'protocol.json'),
        frozen_sha256=f.c.sha(f.ROOT/'runs/frozen.json'),audit_source_sha256=f.c.sha(__file__),post_confirmation_exploration=True,independent_blind_validation=False)
    f.write(f.ROOT/'runs/independent_audit.json',result);print('INDEPENDENT_AUDIT_PASS',len(checks),'fits;',len(confirmation),'confirmed',flush=True)
if __name__=='__main__':main()
