"""Independent DEV scoring and selection audit; imports no new training code."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'refinement_20261018'))
from audit_fusion import sha,read,metric

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
S=P/'lstm_generalization_20261018'
KEYS=['MAE','RMSE','MAPE','M3','M6']

def main():
    protocol=read(S/'protocol.json')
    sources=read(S/'runs/registration.json')['sources']
    for path,h in sources.items():assert sha(P/path)==h,path
    for field in ['starting_weights_sha256','dev_baseline_hashes']:
        for path,h in protocol[field].items():assert sha(P/path)==h,path
    for path,h in protocol['diagnosis_hashes'].items():assert sha(S/path)==h,path
    cpu=read(S/'runs/cpu_verification.json')
    assert cpu['sources']==sources and cpu['device']=='cpu'
    assert cpu['no_dev_scoring_or_confirmation_values'] and len(cpu['checks'])==6
    for r in cpu['checks']:
        for key in ['all_selected_have_finite_nonzero_grad_and_change','all_frozen_bitwise_unchanged',
                    'same_initial_dropout_forward_across_modes','all_training_and_prediction_prefix_tensors_equal',
                    'lag289_safe','fixed_weight_reload_exact']:assert r[key],(r['start'],r['mode'],key)
    data=P/'lstm_scratch/data'
    if not (data/'cell_217_train.csv').exists():data=P/'forecast/data'
    for name,key in [('cell_217_train.csv','train_sha256'),('cell_217_test.csv','test_sha256')]:
        assert sha(data/name)==protocol['data_fingerprint'][key]
    y=pd.read_csv(data/'cell_217_train.csv').iloc[:,1:].to_numpy(dtype=float)
    dev=protocol['development'];assert dev==[720,864,1008]
    seed=protocol['selection_seed'];assert seed==42
    def prediction(path):
        a=np.load(path,allow_pickle=False)
        assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all(),str(path)
        return a
    def scores(arrays):return np.stack([metric(y[o:o+289],a) for o,a in zip(dev,arrays)])
    baseline=scores([prediction(P/protocol['reference']/f'{o}.npy') for o in dev])
    rows=read(S/'runs/all_dev_results.json');frozen=read(S/'runs/frozen.json')
    assert frozen['sources']==sources and frozen['development_only']
    assert len(rows)==protocol['selection_candidates']==18
    seen=set();values={};checked=[];sampling={}
    for row in rows:
        start,mode,step=row['start'],row['mode'],row['extra_step']
        assert start in protocol['starting_recipes'] and mode in protocol['modes']
        assert step in protocol['additional_update_checkpoints']
        assert (start,mode,step) not in seen;seen.add((start,mode,step))
        for path,h in row['input_hashes'].items():assert sha(S/path)==h,path
        arr=[];controls=[];original=[]
        for o in dev:
            d=S/f'runs/models/{start}/{mode}/{seed}/{o}'
            meta=read(d/'complete.json');identity=meta['identity']
            assert identity['sources']==sources and identity['data']==protocol['data_fingerprint']
            assert (identity['start'],identity['mode'],identity['seed'],identity['origin'])==(start,mode,seed,o)
            key=f'lstm_refine_20261018/runs/ssl_models/{start}/{seed}/{o}/step0100.pt'
            assert identity['starting_checkpoint']==protocol['starting_weights_sha256'][key]
            assert identity['additional_checkpoints']==protocol['additional_update_checkpoints']
            assert meta['frozen_parameters_bitwise_unchanged']
            assert meta['trainable_parameters']==row['trainable_parameters']
            sampling.setdefault((start,o),set()).add(identity['sampler_sha256'])
            names=meta['trainable_names']
            if mode=='head':assert set(names)=={'head.0.weight','head.0.bias','head.3.weight','head.3.bias'}
            if mode=='linear':assert set(names)=={'head.3.weight','head.3.bias'}
            if mode=='full':assert all(not n.startswith('reconstruction_head.') for n in names)
            arr.append(prediction(d/f'prediction{step:04}.npy'))
            controls.append(prediction(S/f'runs/models/{start}/full/{seed}/{o}/prediction{step:04}.npy'))
            original.append(prediction(P/f'lstm_refine_20261018/runs/ssl_models/{start}/{seed}/{o}/prediction0100.npy'))
        a=scores(arr);values[row['id']]=np.stack(arr)
        for ref,b in [('vs_pure9',baseline),('vs_full_reset',scores(controls)),('vs_unchanged100',scores(original))]:
            ratios=a/b;saved=row[ref]
            assert np.allclose(ratios,saved['ratios'],rtol=1e-12,atol=1e-12),(row['id'],ref)
            assert abs(ratios.mean()-saved['mean_ratio'])<1e-12
            assert abs(100*(1-ratios.mean())-saved['mean_gain_percent'])<1e-9
            assert abs(100*(ratios.max()-1)-saved['worst_metric_regression_percent'])<1e-9
            assert int((ratios.mean(0)<1).sum())==saved['improved_metrics']
            assert int((ratios.mean(1)<1).sum())==saved['winning_windows']
            assert np.allclose(100*(1-ratios.mean(0)),[saved['mean_metric_gain_percent'][k] for k in KEYS],atol=1e-9,rtol=1e-12)
        m=row['vs_pure9'];eligible=bool(m['mean_ratio']<1 and m['improved_metrics']>=4
            and m['winning_windows']>=2 and m['worst_metric_regression_percent']<=2+1e-7)
        checked.append(dict(id=row['id'],eligible=eligible,**m))
    assert all(len(v)==1 for v in sampling.values())
    eligible_ids={r['id'] for r in checked if r['eligible']}
    ranked=sorted([r for r in rows if r['id'] in eligible_ids],key=lambda r:(
        r['vs_pure9']['improved_metrics']!=5,r['vs_pure9']['mean_ratio'],
        r['vs_pure9']['worst_metric_regression_percent'],r['trainable_parameters'],r['extra_step'],r['id']))
    assert frozen['ranking']==[r['id'] for r in ranked]
    selected=[]
    for r in ranked:
        if all(not np.allclose(values[r['id']],values[c['id']],rtol=0,atol=1e-6) for c in selected):selected.append(r)
        if len(selected)==2:break
    assert selected==frozen['candidates']
    if not selected:
        assert frozen['empty_means_no_confirmation']
        for complete in (S/'runs/models').glob('*/*/*/*/complete.json'):
            identity=read(complete)['identity'];assert identity['origin'] in dev and identity['seed']==seed
        assert not (S/'runs/confirmation.json').exists()
    result=dict(passed=True,independent_metrics=True,same_batch_schedule_verified=True,
        development=checked,frozen=[r['id'] for r in selected],
        protocol_sha256=sha(S/'protocol.json'),source_sha256=sha(__file__),
        frozen_sha256=sha(S/'runs/frozen.json'),exploratory_not_blind=True)
    (ROOT/'pure_independent_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('PARENT_PURE_AUDIT_PASS',len(rows),len(selected))

if __name__=='__main__':main()
