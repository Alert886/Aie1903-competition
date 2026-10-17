"""Independent metric and formula audit; no fitting or reselection on CONF."""
from pathlib import Path
import sys,csv
sys.dont_write_bytecode=True
import numpy as np
import signed as f
def own_metrics(y,p):
    a=abs(y-p);pct=100*a/y
    return np.array([a.mean(),np.sqrt(np.mean((y-p)**2)),pct.mean(),pct[y>=300000].mean(),pct[y>=1000000].mean()])
def report_check(pred,origins,reference,saved,data):
    ratios=[]
    for o,row in zip(origins,saved['folds']):
        assert row['origin']==o;y=data.values[o:o+289]
        m=own_metrics(y,pred[o]);assert np.allclose(m,[f.c.metrics(y,pred[o])[k] for k in f.c.METRICS],rtol=1e-12,atol=1e-10)
        ratio=m/own_metrics(y,f.shared.array(reference,o));assert np.allclose(ratio,row['ratios'],rtol=0,atol=2e-13);ratios.append(ratio)
    ratios=np.array(ratios);assert abs(float(100*(1-ratios.mean()))-saved['mean_gain_percent'])<1e-10
    assert np.allclose(100*(1-ratios.mean(0)),[saved['metric_gain_percent'][k] for k in f.c.METRICS],rtol=0,atol=1e-10)
    wins=int((ratios.mean(0)<1-1e-8).sum());folds=int((ratios.mean(1)<1-1e-8).sum())
    eligible=bool(wins>=4 and folds>len(origins)/2 and ratios.mean()<1-1e-8 and ratios.max()<=1.02+1e-8)
    assert wins==saved['metric_wins'] and folds==saved['fold_wins'] and eligible==saved['eligible']
    return ratios
def formula(row,o):
    pub=f.shared.array(f.G,o);coef=row['coefficients']
    if row.get('control'):return pub+coef[0]*pub
    q=f.expert(row['structure'],o)
    return pub+coef[0]*np.clip(pub/(pub+1e6)*(q-pub),-.5*pub,.5*pub)+coef[1]*pub
def check_restoration(origins,data):
    records=[]
    for structure in f.STRUCTURES:
        for o in origins:
            point=f.expert(structure,o);assert point.shape==(289,217)
            records.append(dict(structure=structure,origin=o,source_point_sha256=f.c.sha(f.PROJECT/'foundation_sundial_20261018/runs/forecasts'/structure/f'{o}.npy'),old_sampling_audit_bound_by_protocol=True))
    return records

def main():
    frozen=f.frozen();data=f.c.Data();dev=f.read(f.ROOT/'runs/development.json');checks=[];aggregation=check_restoration(f.c.DEV,data)
    for row in dev['candidates']+dev['controls']:
        pred={};error=0
        for o in f.c.DEV:
            e=row['predictions'][str(o)];assert f.c.sha(f.PROJECT/e['path'])==e['sha256'];p=np.load(f.PROJECT/e['path'],allow_pickle=False)
            rebuilt=formula(row,o);error=max(error,float(abs(p-rebuilt).max()));assert np.allclose(p,rebuilt,rtol=1e-12,atol=1e-7);pred[o]=p
        ratios={name:report_check(pred,f.c.DEV,base,row[name],data) for name,base in [('target',f.c.BASE),('published',f.G)]}
        protected=[i for i in range(5) if i!=row['excluded']]
        slack=min((1.02-ratios['target']).min(),(1.02-ratios['published']).min(),(.9999-ratios['published'].mean(0)[protected]).min())
        assert abs(slack-row['minimum_slack'])<1e-12
        valid=bool(row['optimizer_success'] and slack>=-1e-8);eligible=bool(not row['control'] and valid and row['target']['eligible'] and row['published']['eligible'])
        assert valid==row['valid'] and eligible==row['eligible_for_freeze']
        checks.append(dict(name=row['name'],max_rebuild_error=error,valid=valid,eligible=eligible))
    native=[]
    for structure in f.STRUCTURES:
        pred={o:f.expert(structure,o) for o in f.c.DEV}
        native.append(dict(name=structure,target=f.report(pred,f.c.DEV,f.c.BASE),published=f.report(pred,f.c.DEV,f.G),diagnostic_only=True))
    confirmation=[]
    if frozen['selected'] and (f.ROOT/'runs/confirmation.json').exists():
        conf=f.read(f.ROOT/'runs/confirmation.json');assert conf['frozen_sha256']==f.c.sha(f.ROOT/'runs/frozen.json')
        for row in conf['candidates']:
            pred={};errors=[]
            for o in f.c.ALL+[1728]:
                e=row['predictions'][str(o)];assert f.c.sha(f.PROJECT/e['path'])==e['sha256'];p=np.load(f.PROJECT/e['path'],allow_pickle=False);rebuilt=formula(row['recipe'],o)
                error=float(abs(p-rebuilt).max());assert np.allclose(p,rebuilt,rtol=1e-12,atol=1e-7);pred[o]=p;errors.append(dict(origin=o,max_error=error))
            for ref,base in [('target',f.c.BASE),('published',f.G)]:
                for group,origins in [('development',f.c.DEV),('confirmation',f.c.CONF),('all',f.c.ALL)]:report_check(pred,origins,base,row[ref][group],data)
            assert row['qualifies_upgrade']==bool(row['target']['all']['eligible'] and row['published']['all']['eligible'])
            path=f.PROJECT/row['official_csv']['path'];assert f.c.sha(path)==row['official_csv']['sha256']
            with path.open(encoding='utf-8',newline='') as fh:rows=list(csv.reader(fh))
            assert rows[0]==['timestamp',*data.columns] and len(rows)==290 and all(len(r)==218 for r in rows)
            assert [r[0] for r in rows[1:]]==data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
            assert np.allclose(np.array([r[1:] for r in rows[1:]],dtype=float),pred[1728],rtol=0,atol=1e-7)
            confirmation.append(dict(name=row['name'],all7_rebuild=errors,official_shape=[289,218],official_sha256=row['official_csv']['sha256']))
    pending=bool(frozen['selected'] and not (f.ROOT/'runs/confirmation.json').exists())
    f.write(f.ROOT/'runs'/('development_audit.json' if pending else 'independent_audit.json'),dict(confirmation_pending=pending,selection_addendum_sha256=f.c.sha(f.ROOT/'selection_addendum.json'),passed=True,point_restoration=aggregation,all54_DEV=checks,selected=[r['name'] for r in frozen['selected']],confirmation=confirmation,native_DEV=native,
        source_registration_sha256=f.c.sha(f.ROOT/'source_registration.json'),protocol_sha256=f.c.sha(f.ROOT/'protocol.json'),frozen_sha256=f.c.sha(f.ROOT/'runs/frozen.json'),audit_source_sha256=f.c.sha(__file__),post_confirmation_exploration=True,independent_blind_validation=False))
    print('INDEPENDENT_AUDIT_PASS',len(checks),'fits;',len(confirmation),'confirmed',flush=True)
if __name__=='__main__':main()
