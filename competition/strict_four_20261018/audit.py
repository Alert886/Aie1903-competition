"""Independent sample-risk, fusion, metric and freeze verification.

Does not import decision.py, fit.py or the production metric function.
"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'refinement_20261018'))
from audit_fusion import sha,read,metric
DEV=[720,864,1008];M=['MAE','RMSE','MAPE','M3','M6']

def main():
    protocol=read(ROOT/'protocol.json')
    for field in ['source_sha256','input_sha256']:
        for path,h in protocol[field].items():assert sha(P/path)==h,path
    data=P/'lstm_scratch/data'
    if not (data/'cell_217_train.csv').exists():data=P/'forecast/data'
    assert sha(data/'cell_217_train.csv')==protocol['data']['train_sha256']
    values=pd.read_csv(data/'cell_217_train.csv').iloc[:,1:].to_numpy(dtype=float)
    S=P/'foundation_sundial_20261018';RISK=P/'sundial_decision_20261018';points={};checks=[]
    future=(ROOT/'runs/future_verification.json').exists()
    if future:
        fv=read(ROOT/'runs/future_verification.json');assert fv['passed'] and fv['reload_max_error']==0
        assert fv['future_registration_sha256']==sha(ROOT/'future_registration.json')
        for f,h in read(ROOT/'future_registration.json')['source_sha256'].items():assert sha(P/f)==h,f
        assert all(x['prefix_mutation_max_error']==x['step289_max_error']==0 for x in fv['checks'])
    for config in protocol['configs']:
        for o in (DEV+[576,1152,1439,1728] if future and config=='raw_c288' else DEV):
            arrays=[]
            for seed in [42,1903,2026]:
                path=(S if o in DEV else ROOT)/'runs/samples'/config/str(o)/f'seed{seed}.npy'
                a=np.load(path,allow_pickle=False)
                meta=read(path.with_suffix('.json'))
                assert a.shape==(217,128,289) and meta['sha256']==sha(path)
                if o in DEV:
                    assert meta['protocol_sha256']==sha(S/'protocol.json')
                    assert meta['source_registration_sha256']==sha(S/'source_registration.json')
                else:
                    assert meta['future_registration_sha256']==sha(ROOT/'future_registration.json')
                a=a.astype(float)
                if config.startswith('log1p'):a=np.expm1(a)
                arrays.append(np.maximum(a,1))
            y=np.concatenate(arrays,axis=1).transpose(2,0,1).reshape(-1,384)/1e6
            norm=metric(np.ascontiguousarray(values[288:o]),np.ascontiguousarray(values[:o-288]))
            norm[:2]/=1e6
            p3=max(float(np.mean(y>=.3)),1e-8);p6=max(float(np.mean(y>=1)),1e-8)
            weight=(1/norm[0]+100/y/norm[2]+100*(y>=.3)/y/p3/norm[3]+100*(y>=1)/y/p6/norm[4])/384
            for decision in protocol['decisions']:
                name=f'{config}_{decision}'
                point_root=RISK if o in DEV else ROOT
                path=point_root/'runs/forecasts'/name/f'{o}.npy'
                a=np.load(path,allow_pickle=False);meta=read(path.with_suffix('.json'))
                assert sha(path)==meta['sha256'] and meta['protocol_sha256']==sha(point_root/'protocol.json')
                assert meta['prefix_mutation'] and meta['diagnostics']['converged']
                assert np.allclose(norm,[meta['normalizers'][m] for m in M],rtol=1e-13,atol=0)
                assert a.shape==(289,217) and np.isfinite(a).all() and (a>=1-1e-9).all()
                z=a.reshape(-1)/1e6
                if decision=='mape':
                    w=1/y;total=w.sum(1)
                    below=(w*(y<z[:,None])).sum(1);above=(w*(y>z[:,None])).sum(1)
                    violation=float(max(np.max((below-.5*total)/total),np.max((above-.5*total)/total),0))
                    # Multiplication by1e6 and division roundoff may turn an equal atom into <.
                    close=np.isclose(y,z[:,None],rtol=1e-14,atol=0)
                    below=(w*((y<z[:,None])&~close)).sum(1);above=(w*((y>z[:,None])&~close)).sum(1)
                    violation=float(max(np.max((below-.5*total)/total),np.max((above-.5*total)/total),0))
                    assert violation<1e-12
                else:
                    e=z[:,None]-y
                    r=float(np.sqrt(np.mean(e*e)))
                    smooth=(z-y.mean(1))/(norm[1]*r)
                    close=np.isclose(y,z[:,None],rtol=1e-14,atol=0)
                    sign=np.sign(e);sign[close]=0
                    mid=(weight*sign).sum(1)+smooth
                    jump=(weight*close).sum(1)
                    residual=np.maximum(0,np.abs(mid)-jump)
                    violation=float(residual.max())
                    assert violation<1e-5,(name,o,violation)
                    risk=float(np.mean(np.sum(weight*abs(e),1))+r/norm[1])
                    assert np.isclose(risk,meta['diagnostics']['risk_trace'][-1],rtol=1e-12,atol=1e-12)
                points[name,o]=a
                checks.append(dict(name=name,origin=o,optimality_violation=violation))
            print('AUDIT_RISK',config,o,flush=True)
    frozen=read(ROOT/'runs/frozen.json');dev=read(ROOT/'runs/development.json')
    assert frozen['protocol_sha256']==sha(ROOT/'protocol.json')
    assert frozen['development_sha256']==sha(ROOT/'runs/development.json')
    assert len(dev['candidates'])==48 and len(dev['controls'])==6
    refs={'target':P/'accuracy_seed_next/runs/objective_blend/equal_average',
          'published':P/'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'}
    reviews=[];native=[]
    for name in sorted({k[0] for k in points}):
        rr=np.array([metric(values[o:o+289],points[name,o])/metric(values[o:o+289],np.load(refs['published']/f'{o}.npy',allow_pickle=False)) for o in DEV])
        native.append(dict(name=name,mean_gain_percent=float(100*(1-rr.mean())),metric_gain_percent=dict(zip(M,(100*(1-rr.mean(0))).tolist()))))
    for row in dev['candidates']+dev['controls']:
        coef=row['coefficients'];ratios={k:[] for k in refs}
        assert abs(coef[-1])<=.005+1e-12
        if not row['control']:assert 0<=coef[0]<=.6+1e-12
        for o in DEV:
            g=np.load(refs['published']/f'{o}.npy',allow_pickle=False)
            expected=g*(1+coef[-1])
            if not row['control']:expected=expected+coef[0]*g/(g+1e6)*(points[row['structure'],o]-g)
            info=row['predictions'][str(o)];assert sha(P/info['path'])==info['sha256']
            actual=np.load(P/info['path'],allow_pickle=False)
            assert np.allclose(actual,expected,rtol=1e-13,atol=1e-8)
            for key,ref in refs.items():ratios[key].append(metric(values[o:o+289],actual)/metric(values[o:o+289],np.load(ref/f'{o}.npy',allow_pickle=False)))
        qualifies=[]
        for key,rs in ratios.items():
            rr=np.array(rs);saved=row[key]
            assert np.allclose(rr,[r['ratios'] for r in saved['folds']],rtol=1e-12,atol=0)
            wins=int((rr.mean(0)<1-1e-8).sum());folds=int((rr.mean(1)<1-1e-8).sum())
            eligible=bool(wins>=4 and folds>=2 and rr.mean()<1-1e-8 and rr.max()<=1.02+1e-8)
            assert wins==saved['metric_wins'] and folds==saved['fold_wins'] and eligible==saved['eligible']
            qualifies.append(eligible)
        protected=[i for i in range(5) if i!=row['excluded']]
        slack=min((1.02-np.array(ratios['target'])).min(),(1.02-np.array(ratios['published'])).min(),(1-1e-4-np.array(ratios['published']).mean(0)[protected]).min())
        valid=bool(row['optimizer_success'] and slack>=-1e-8)
        assert valid==row['valid']
        eligible=bool(not row['control'] and valid and all(qualifies))
        assert eligible==row['eligible_for_freeze']
        reviews.append(dict(name=row['name'],coefficients=coef,eligible=eligible,published_gain=row['published']['mean_gain_percent']))
    candidates=[r for r in dev['candidates'] if r['eligible_for_freeze']]
    key=lambda r:(-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name'])
    chosen=sorted([r for r in candidates if r['published']['preferred']],key=key)[:1]
    for row in sorted(candidates,key=key):
        if not any(all(np.allclose(np.load(P/row['predictions'][str(o)]['path']),np.load(P/r['predictions'][str(o)]['path']),rtol=1e-10,atol=1e-6) for o in DEV) for r in chosen):chosen.append(row)
        if len(chosen)==2:break
    assert [r['name'] for r in chosen]==[r['name'] for r in frozen['selected']]
    if not chosen:assert not (ROOT/'runs/confirmation.json').exists()
    if (ROOT/'runs/confirmation.json').exists():
        cr=read(ROOT/'runs/confirmation.json');assert cr['frozen_sha256']==sha(ROOT/'runs/frozen.json')
        for row in cr['candidates']:
            recipe=row['recipe'];coef=recipe['coefficients']
            for o in [576,720,864,1008,1152,1439,1728]:
                g=np.load(refs['published']/f'{o}.npy');q=points[recipe['structure'],o]
                expected=g*(1+coef[-1])+coef[0]*g/(g+1e6)*(q-g)
                info=row['predictions'][str(o)];assert sha(P/info['path'])==info['sha256']
                assert np.allclose(expected,np.load(P/info['path']),rtol=1e-13,atol=1e-8)
            for key,ref in refs.items():
                for group,origins in [('development',DEV),('confirmation',[576,1152,1439]),('all',[576,720,864,1008,1152,1439])]:
                    rr=np.array([metric(values[o:o+289],np.load(P/row['predictions'][str(o)]['path']))/metric(values[o:o+289],np.load(ref/f'{o}.npy')) for o in origins])
                    assert np.allclose(rr,[x['ratios'] for x in row[key][group]['folds']],rtol=1e-12,atol=0)
                    wins=int((rr.mean(0)<1-1e-8).sum());folds=int((rr.mean(1)<1-1e-8).sum())
                    eligible=bool(wins>=4 and folds>len(origins)/2 and rr.mean()<1-1e-8 and rr.max()<=1.02+1e-8)
                    assert row[key][group]['eligible']==eligible
            assert row['qualifies_upgrade']==bool(row['target']['all']['eligible'] and row['published']['all']['eligible'])
            csv=P/row['official_csv']['path'];assert sha(csv)==row['official_csv']['sha256']
            frame=pd.read_csv(csv);template=pd.read_csv(data/'cell_217_test.csv')
            assert frame.shape==(289,218) and list(frame.columns)==list(template.columns)
            assert frame.iloc[:,0].tolist()==template.iloc[:,0].tolist()
            assert np.isfinite(frame.iloc[:,1:].to_numpy()).all() and (frame.iloc[:,1:].to_numpy()>=0).all()
    output=dict(passed=True,protocol_sha256=sha(ROOT/'protocol.json'),frozen_sha256=sha(ROOT/'runs/frozen.json'),
        source_sha256=sha(Path(__file__)),risk_checks=checks,development=reviews,native=native,
        selected=[r['name'] for r in chosen],CONF_read=future)
    (ROOT/'runs/independent_audit.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print('INDEPENDENT_AUDIT_PASS',len(checks),len(reviews),output['selected'],flush=True)

if __name__=='__main__':main()
