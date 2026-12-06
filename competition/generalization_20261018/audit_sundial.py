"""Parent audit independent of the Sundial fitting and inference modules."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'refinement_20261018'))
from audit_fusion import sha, read, metric

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
S = P/'foundation_sundial_20261018'
DEV = [720,864,1008]
ALL = [576,720,864,1008,1152,1439]
M = ['MAE','RMSE','MAPE','M3','M6']

def main():
    protocol=read(S/'protocol.json'); reg=read(S/'source_registration.json')
    assert sha(S/'protocol.json') == reg['protocol_sha256']
    amendment=read(S/'median_compat_amendment.json')
    assert sha(S/'median_compat_amendment.json')==protocol['pre_forecast_compat_amendment_sha256']
    assert sha(S/'deterministic_median.py')==amendment['adapter_sha256']
    for key in ['no_GPU_forecasts_or_scores_before','official_model_code_unchanged',
                'experiment_matrix_unchanged','numerical_tolerance_not_relaxed']:assert amendment[key]
    for field in ['source_sha256','development_input_sha256']:
        for path,h in reg[field].items():
            assert sha(P/path)==h,path
    verification=read(S/'runs/model_verification.json')
    assert verification['passed'] and verification['three_seeds_pooled_before_selection']
    assert verification['protocol_sha256']==sha(S/'protocol.json')
    assert verification['source_registration_sha256']==sha(S/'source_registration.json')
    smoke=read(S/'runs/cpu_smoke.json')
    assert smoke['passed'] and smoke['shape']==[1,2,289] and smoke['max_repeat_error']==0
    assert smoke['protocol_sha256']==sha(S/'protocol.json')
    assert smoke['source_registration_sha256']==sha(S/'source_registration.json')
    names={c['name'] for c in protocol['configs']}
    assert {r['config'] for r in verification['prefix_mutation_checks']}==names
    assert {r['config'] for r in verification['reloads']}==names
    for r in verification['prefix_mutation_checks']:
        assert r['future_mutation_max_error']==r['step289_max_error']==0
    for r in verification['reloads']:
        assert r['checkpoint_reload_max_error']==r['step289_max_error']==0
    frozen=read(S/'runs/frozen.json'); dev=read(S/'runs/development.json')
    assert frozen['development_sha256']==sha(S/'runs/development.json')
    assert frozen['source_registration_sha256']==sha(S/'source_registration.json')
    assert frozen['protocol_sha256']==sha(S/'protocol.json')
    assert len(dev['candidates'])==48 and len(dev['controls'])==6
    data=P/'lstm_scratch/data'
    if not (data/'cell_217_train.csv').exists():data=P/'forecast/data'
    assert sha(data/'cell_217_train.csv')==protocol['data']['train_sha256']
    assert sha(data/'cell_217_test.csv')==protocol['data']['test_sha256']
    y=pd.read_csv(data/'cell_217_train.csv').iloc[:,1:].to_numpy(dtype=float)
    template=pd.read_csv(data/'cell_217_test.csv')
    def load(path,o):
        a=np.load(P/path/f'{o}.npy',allow_pickle=False)
        assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
        return a
    point_cache={};aggregation_checks=[];numeric_comparisons=[]
    def compare_aggregation(saved,calculated,cfg,o,estimator,seed):
        # CPU expm1 implementations differ by a few float64 ulps across platforms.
        # This is a fresh Windows mathematical recomputation, not a relaxation of
        # the separate same-machine GPU repeat/reload equality checks above.
        exact=bool(np.array_equal(saved,calculated))
        delta=np.abs(saved-calculated)
        relative=np.divide(delta,np.abs(saved),out=np.zeros_like(delta),where=saved!=0)
        if cfg['transform']=='raw':assert exact
        else:assert np.allclose(saved,calculated,rtol=1e-14,atol=0),(cfg['name'],o,seed,estimator,float(delta.max()),float(relative.max()))
        numeric_comparisons.append(dict(config=cfg['name'],origin=o,estimator=estimator,seed=seed,
            exact=exact,max_absolute_difference=float(delta.max()),max_relative_difference=float(relative.max()),
            relative_tolerance=0 if cfg['transform']=='raw' else 1e-14,absolute_tolerance=0))
        return exact
    def q(path,o):
        file=P/path/f'{o}.npy'; name=file.parent.name
        if (name,o) in point_cache:return point_cache[name,o]
        cfgname,decision=name.rsplit('_',1)
        cfg=next(c for c in protocol['configs'] if c['name']==cfgname)
        prefix=y[o-cfg['context']:o].T.copy().astype(np.float64)
        if cfg['transform']=='log1p':prefix=np.log1p(prefix)
        prefix=prefix.astype(np.float32)
        input_hash=hashlib.sha256(prefix.tobytes()).hexdigest()
        draws=[];records=[]
        for seed in protocol['inference']['seeds']:
            sample=S/'runs/samples'/cfgname/str(o)/f'seed{seed}.npy'
            sm=read(sample.with_suffix('.json'))
            assert sm['sha256']==sha(sample)
            assert sm['protocol_sha256']==sha(S/'protocol.json')
            assert sm['source_registration_sha256']==sha(S/'source_registration.json')
            assert sm['seed']==seed and sm['origin']==o and sm['config']==cfg
            assert sm['input_sha256']==input_hash
            assert sm['batch_rng_seeds']==[seed+1000003*o+1009*j for j in range(0,217,8)]
            raw=np.load(sample,allow_pickle=False)
            assert raw.shape==(217,128,289) and raw.dtype==np.float32 and np.isfinite(raw).all()
            values=raw.astype(np.float64)
            with np.errstate(over='raise',invalid='raise'):
                if cfg['transform']=='log1p':values=np.expm1(values)
                else:assert cfg['transform']=='raw'
            assert np.isfinite(values).all()
            values=np.maximum(values,0);draws.append(values)
            records.append(dict(path=sample.relative_to(P).as_posix(),sha256=sha(sample),seed=seed))
            for estimator in ['mean','median']:
                calculated=(values.mean(1) if estimator=='mean' else np.median(values,axis=1)).T
                saved=np.load(S/'runs/forecasts'/f'{cfgname}_{estimator}_seed{seed}'/f'{o}.npy',allow_pickle=False)
                compare_aggregation(saved,calculated,cfg,o,estimator,seed)
        values=np.concatenate(draws,axis=1);assert values.shape==(217,384,289)
        for estimator in ['mean','median']:
            calculated=(values.mean(1) if estimator=='mean' else np.median(values,axis=1)).T
            saved_file=S/'runs/forecasts'/f'{cfgname}_{estimator}'/f'{o}.npy'
            meta=read(saved_file.with_suffix('.json'))
            assert meta['sha256']==sha(saved_file) and meta['prefix_mutation']
            assert meta['protocol_sha256']==sha(S/'protocol.json')
            assert meta['source_registration_sha256']==sha(S/'source_registration.json')
            assert meta['origin']==o and meta['config']==cfg and meta['decision']==estimator
            assert meta['pooled_samples']==384 and meta['seeds']==[42,1903,2026]
            assert meta['project_draws_before_aggregation']
            assert [{k:r[k] for k in ['path','sha256','seed']} for r in meta['input_records']]==records
            for r in meta['input_records']:
                assert r['metadata_sha256']==sha((P/r['path']).with_suffix('.json'))
                assert r['input_sha256']==input_hash
            a=np.load(saved_file,allow_pickle=False)
            assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
            compare_aggregation(a,calculated,cfg,o,estimator,'pooled')
            point_cache[f'{cfgname}_{estimator}',o]=a
        aggregation_checks.append(dict(config=cfgname,origin=o,seeds=[42,1903,2026],samples=384,
            mean_and_median_checked=True,all_aggregations_exact=all(r['exact'] for r in numeric_comparisons if r['config']==cfgname and r['origin']==o)))
        return point_cache[name,o]
    def reconstruct(row,o):
        pub=load(protocol['published_anchor'],o); coefficients=row['coefficients']
        if row['control']:return pub+coefficients[0]*pub
        a,cal=coefficients
        expert=q('foundation_sundial_20261018/runs/forecasts/'+row['structure'],o)
        assert row['structure'] in [c['name']+'_'+d for c in protocol['configs'] for d in ['mean','median']] and 0<=a<=.6
        d=pub/(pub+1e6)*(expert-pub)
        assert abs(cal)<=.005+1e-12
        return pub+a*d+cal*pub
    def check(row,origins,saved_reports):
        errors=[]; ratios={ref:[] for ref in ['target','published']}
        for o in origins:
            record=row['predictions'][str(o)];file=P/record['path']
            assert sha(file)==record['sha256']
            a=np.load(file,allow_pickle=False); rebuilt=reconstruct(row.get('recipe',row),o)
            assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
            errors.append(float(abs(a-rebuilt).max()))
            assert np.allclose(a,rebuilt,rtol=1e-13,atol=1e-7)
            if o==1728:
                csv=pd.read_csv(P/row['official_csv']['path'])
                assert csv.shape==(289,218) and list(csv.columns)==list(template.columns)
                assert csv['timestamp'].equals(template['timestamp'])
                assert np.allclose(csv.iloc[:,1:].to_numpy(),a,rtol=1e-14,atol=1e-7)
                assert sha(P/row['official_csv']['path'])==row['official_csv']['sha256']
            else:
                for ref,path in [('target',protocol['objective_reference']),('published',protocol['published_anchor'])]:
                    ratios[ref].append(metric(y[o:o+289],a)/metric(y[o:o+289],load(path,o)))
        for ref,v in ratios.items():
            r=np.asarray(v);saved=saved_reports[ref]
            assert abs(100*(1-r.mean())-saved['mean_gain_percent'])<1e-10
            assert np.allclose(r,[z['ratios'] for z in saved['folds']],rtol=1e-12,atol=1e-12)
            wins=int((r.mean(0)<1-1e-8).sum());folds=int((r.mean(1)<1-1e-8).sum())
            assert wins==saved['metric_wins'] and folds==saved['fold_wins']
            eligible=bool(wins>=4 and folds>len(r)/2 and r.mean()<1-1e-8 and r.max()<=1.02+1e-8)
            assert eligible==saved['eligible'] and (eligible and wins==5)==saved['preferred']
        if 'eligible_for_freeze' in row:
            rt=np.asarray(ratios['target']);rp=np.asarray(ratios['published'])
            protected=[i for i in range(5) if i!=row['excluded']]
            slacks=[*(1.02-rt).ravel(),*(1.02-rp).ravel(),*(1-rp.mean(0)[protected])]
            valid=bool(row['optimizer_success'] and min(slacks)>=-1e-8)
            assert valid==row['valid']
            assert bool(not row['control'] and valid and all(saved_reports[k]['eligible'] for k in saved_reports))==row['eligible_for_freeze']
        return dict(name=row['name'],max_rebuild_error=max(errors),
                    mean_gain_percent=saved_reports['target']['mean_gain_percent'],
                    published_gain_percent=saved_reports['published']['mean_gain_percent'])
    development=[check(r,DEV,{k:r[k] for k in ['target','published']}) for r in dev['candidates']+dev['controls']]
    eligible=[r for r in dev['candidates'] if r['eligible_for_freeze']]
    key=lambda r:(-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name'])
    expected=sorted([r for r in eligible if r['published']['preferred']],key=key)[:1]
    for row in sorted(eligible,key=key):
        duplicate=any(all(np.allclose(np.load(P/row['predictions'][str(o)]['path'],allow_pickle=False),
                                      np.load(P/r['predictions'][str(o)]['path'],allow_pickle=False),
                                      rtol=1e-10,atol=1e-6) for o in DEV) for r in expected)
        if not duplicate:expected.append(row)
        if len(expected)==2:break
    assert [r['name'] for r in expected]==[r['name'] for r in frozen['selected']]
    confirmation=[]
    if expected:
        conf=read(S/'runs/confirmation.json');assert conf['frozen_sha256']==sha(S/'runs/frozen.json')
        assert [r['name'] for r in conf['candidates']]==[r['name'] for r in expected]
        for path,h in read(S/'runs/confirmation_binding.json')['input_sha256'].items():assert sha(P/path)==h
        confirmation=[check(r,ALL+[1728],{k:r[k]['all'] for k in ['target','published']}) for r in conf['candidates']]
    else:
        assert frozen['CONF_not_read']
        assert not (S/'runs/confirmation.json').exists()
        for cfg in protocol['configs']:
            assert {int(p.parent.name) for p in (S/'runs/samples'/cfg['name']).glob('*/*.npy')}==set(DEV)
    native=[]
    for cfg in protocol['configs']:
        for decision in ['mean','median']:
            name=cfg['name']+'_'+decision
            ratios=np.stack([metric(y[o:o+289],point_cache[name,o])/metric(y[o:o+289],load(protocol['published_anchor'],o)) for o in DEV])
            native.append(dict(name=name,mean_gain_percent=float(100*(1-ratios.mean())),
                metric_gain_percent=dict(zip(M,(100*(1-ratios.mean(0))).tolist())),
                metric_wins=int((ratios.mean(0)<1-1e-8).sum()),fold_wins=int((ratios.mean(1)<1-1e-8).sum()),ratios=ratios.tolist()))
    result=dict(passed=True,independent_formula_and_metrics=True,dev_selection_reconstructed=True,
                development=development,confirmation=confirmation,no_confirmation_reselection=True,
                source_sha256=sha(__file__),protocol_sha256=sha(S/'protocol.json'),
                sample_aggregation=aggregation_checks,
                cross_platform_aggregation_comparisons=numeric_comparisons,
                native_development_vs_published=native,
                frozen_sha256=sha(S/'runs/frozen.json'),exploratory_not_blind=True)
    (ROOT/'sundial_independent_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('PARENT_SUNDIAL_AUDIT_PASS',len(development),len(confirmation))

if __name__=='__main__':main()
