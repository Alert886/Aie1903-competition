"""Parent audit independent of the t0-gamma fitting and inference modules."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'refinement_20261018'))
from audit_fusion import sha, read, metric

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
S = P/'foundation_t0_20261018'
DEV = [720,864,1008]
ALL = [576,720,864,1008,1152,1439]
M = ['MAE','RMSE','MAPE','M3','M6']

def main():
    protocol=read(S/'protocol.json'); reg=read(S/'source_registration.json')
    assert sha(S/'protocol.json') == reg['protocol_sha256']
    for field in ['source_sha256','development_input_sha256']:
        for path,h in reg[field].items():
            assert sha(P/path)==h,path
    analysis=read(S/'analysis_source_registration.json')
    assert analysis['original_source_sha256']==sha(S/'fit_t0.py')
    assert analysis['corrected_source_sha256']==sha(S/'fit_t0_fixed.py')
    assert analysis['source_registration_sha256']==sha(S/'source_registration.json')
    assert analysis['protocol_sha256']==sha(S/'protocol.json')
    assert analysis['no_scores_read'] and analysis['model_inputs_and_selection_unchanged']
    verification=read(S/'runs/model_verification.json')
    assert verification['passed'] and verification['native_quantile_count']==21
    assert verification['checkpoint_sha256']==protocol['checkpoint']['files']['model.safetensors']['sha256']
    for record in [verification]:
        assert record['protocol_sha256']==sha(S/'protocol.json')
        assert record['source_registration_sha256']==sha(S/'source_registration.json')
    names={c['name'] for c in protocol['configs']}
    assert {r['config'] for r in verification['prefix_mutation_checks']}==names
    assert {r['config'] for r in verification['reloads']}==names
    for r in verification['prefix_mutation_checks']:
        assert r['actual_future_mutation_max_error']==r['step289_max_error']==0
        assert r['calendar_values_unchanged']
    for r in verification['reloads']:
        assert r['checkpoint_reload_max_error']==r['step289_max_error']==0
    frozen=read(S/'runs/frozen.json'); dev=read(S/'runs/development.json')
    assert frozen['development_sha256']==sha(S/'runs/development.json')
    assert frozen['source_registration_sha256']==sha(S/'source_registration.json')
    assert frozen['protocol_sha256']==sha(S/'protocol.json')
    assert frozen['analysis_source_registration_sha256']==sha(S/'analysis_source_registration.json')
    assert len(dev['candidates'])==24 and len(dev['controls'])==6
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
    def q(path,o):
        file=P/path/f'{o}.npy'; meta=read(file.with_suffix('.json'))
        assert meta['sha256']==sha(file) and meta['prefix_mutation'] and meta['known_calendar_only']
        assert meta['protocol_sha256']==sha(S/'protocol.json')
        assert meta['source_registration_sha256']==sha(S/'source_registration.json')
        assert meta['origin']==o and meta['config'] in protocol['configs']
        assert meta['config']['name']==file.parent.name
        assert meta['quantiles']==protocol['inference']['quantiles']
        native=np.load(file,allow_pickle=False)
        assert list(native.shape)==meta['native_shape']==[217,21,289]
        assert np.isfinite(native).all() and (native>=0).all()
        return native[:,meta['quantiles'].index(.5),:].T
    def reconstruct(row,o):
        pub=load(protocol['published_anchor'],o); coefficients=row['coefficients']
        if row['control']:return pub+coefficients[0]*pub
        a,cal=coefficients
        expert=q('foundation_t0_20261018/runs/forecasts/'+row['structure'],o)
        assert row['structure'] in [c['name'] for c in protocol['configs']] and 0<=a<=.6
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
            assert {int(p.stem) for p in (S/'runs/forecasts'/cfg['name']).glob('*.npy')}==set(DEV)
    result=dict(passed=True,independent_formula_and_metrics=True,dev_selection_reconstructed=True,
                development=development,confirmation=confirmation,no_confirmation_reselection=True,
                source_sha256=sha(__file__),protocol_sha256=sha(S/'protocol.json'),
                analysis_source_registration_sha256=sha(S/'analysis_source_registration.json'),
                frozen_sha256=sha(S/'runs/frozen.json'),exploratory_not_blind=True)
    (ROOT/'t0_independent_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('PARENT_T0_AUDIT_PASS',len(development),len(confirmation))

if __name__=='__main__':main()
