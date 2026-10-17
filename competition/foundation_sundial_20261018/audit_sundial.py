"""Independent metric and formula audit; no fitting or reselection on CONF."""
from pathlib import Path
import sys,csv
sys.dont_write_bytecode=True
import numpy as np
import fit_sundial as f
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
    q=np.load(f.ROOT/'runs/forecasts'/row['structure']/f'{o}.npy',allow_pickle=False)
    return pub+coef[0]*(pub/(pub+1e6)*(q-pub))+coef[1]*pub
def check_aggregation(origins,data):
    records=[];p=f.read(f.ROOT/'protocol.json')
    for cfg in p['configs']:
        for o in origins:
            samples=[]
            for seed in [42,1903,2026]:
                path=f.ROOT/'runs/samples'/cfg['name']/str(o)/f'seed{seed}.npy';meta=f.read(path.with_suffix('.json'))
                assert meta['sha256']==f.c.sha(path) and meta['protocol_sha256']==f.c.sha(f.ROOT/'protocol.json') and meta['source_registration_sha256']==f.c.sha(f.ROOT/'source_registration.json')
                import hashlib
                x=f.runtime.inputs(data.values,o,cfg);assert hashlib.sha256(x.tobytes()).hexdigest()==meta['input_sha256']
                raw=np.load(path,allow_pickle=False);assert raw.shape==(217,128,289) and raw.dtype==np.float32
                restored=raw.astype(np.float64)
                with np.errstate(over='raise',invalid='raise'):
                    if cfg['transform']=='log1p':restored=np.expm1(restored)
                restored=np.maximum(restored,0);assert np.isfinite(restored).all();samples.append(restored)
                for decision in ['mean','median']:
                    q=(restored.mean(1) if decision=='mean' else np.median(restored,axis=1)).T
                    saved=np.load(f.ROOT/'runs/forecasts'/f"{cfg['name']}_{decision}_seed{seed}"/f'{o}.npy',allow_pickle=False);assert np.allclose(q,saved,rtol=1e-12,atol=1e-8)
            combined=np.concatenate(samples,axis=1);assert combined.shape==(217,384,289)
            errors={}
            for decision in ['mean','median']:
                q=(combined.mean(1) if decision=='mean' else np.median(combined,axis=1)).T;saved=f.expert(cfg['name']+'_'+decision,o)
                assert np.allclose(q,saved,rtol=1e-12,atol=1e-8);errors[decision]=float(abs(q-saved).max())
            records.append(dict(config=cfg['name'],origin=o,pooled_draws=384,errors=errors,median_definition='NumPy even-count midpoint average; concatenate seeds first'))
    return records

def main():
    frozen=f.frozen();data=f.c.Data();dev=f.read(f.ROOT/'runs/development.json');checks=[];aggregation=check_aggregation(f.c.DEV,data)
    for row in dev['candidates']+dev['controls']:
        pred={};error=0
        for o in f.c.DEV:
            e=row['predictions'][str(o)];assert f.c.sha(f.PROJECT/e['path'])==e['sha256'];p=np.load(f.PROJECT/e['path'],allow_pickle=False)
            rebuilt=formula(row,o);error=max(error,float(abs(p-rebuilt).max()));assert np.allclose(p,rebuilt,rtol=1e-12,atol=1e-7);pred[o]=p
        ratios={name:report_check(pred,f.c.DEV,base,row[name],data) for name,base in [('target',f.c.BASE),('published',f.G)]}
        protected=[i for i in range(5) if i!=row['excluded']]
        slack=min((1.02-ratios['target']).min(),(1.02-ratios['published']).min(),(1-ratios['published'].mean(0)[protected]).min())
        assert abs(slack-row['minimum_slack'])<1e-12
        valid=bool(row['optimizer_success'] and slack>=-1e-8);eligible=bool(not row['control'] and valid and row['target']['eligible'] and row['published']['eligible'])
        assert valid==row['valid'] and eligible==row['eligible_for_freeze']
        checks.append(dict(name=row['name'],max_rebuild_error=error,valid=valid,eligible=eligible))
    native=[]
    for structure in f.STRUCTURES:
        pred={o:f.expert(structure,o) for o in f.c.DEV}
        native.append(dict(name=structure,target=f.report(pred,f.c.DEV,f.c.BASE),published=f.report(pred,f.c.DEV,f.G),diagnostic_only=True))
    confirmation=[]
    if frozen['selected']:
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
    f.write(f.ROOT/'runs/independent_audit.json',dict(passed=True,sample_aggregation=aggregation,all54_DEV=checks,selected=[r['name'] for r in frozen['selected']],confirmation=confirmation,native_DEV=native,
        source_registration_sha256=f.c.sha(f.ROOT/'source_registration.json'),protocol_sha256=f.c.sha(f.ROOT/'protocol.json'),frozen_sha256=f.c.sha(f.ROOT/'runs/frozen.json'),audit_source_sha256=f.c.sha(__file__),post_confirmation_exploration=True,independent_blind_validation=False))
    print('INDEPENDENT_AUDIT_PASS',len(checks),'fits;',len(confirmation),'confirmed',flush=True)
if __name__=='__main__':main()
