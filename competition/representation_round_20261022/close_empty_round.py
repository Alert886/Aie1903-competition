"""Close only an empty selection; never converts a failed candidate to a release."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'mechanism_round_20261020'))
import evaluation as ev
from audit import metrics

def main():
    ev.verify_baseline()
    assert ev.Data().fingerprint==ev.read(R/'baseline_registration.json')['data']
    fusion=ev.read(R/'fusion_audit.json')
    assert fusion['passed'] and all(not b['selected'] for b in fusion['branches'])
    pure=P/'lstm_bottleneck_20261022'
    frozen=ev.read(pure/'runs/frozen.json')
    assert frozen['status']=='empty' and not frozen['candidates'] and not frozen['CONF_read']
    assert ev.read(pure/'runs/audit_cuda.json')['passed']
    registration=ev.read(pure/'runs/registration.json')
    for name,digest in registration['sources'].items():assert ev.sha(P/name)==digest,name
    rows=ev.read(pure/'runs/all_dev_results.json')
    y=pd.read_csv(P/'lstm_scratch/data/cell_217_train.csv',nrows=1297).iloc[:,1:].to_numpy(float)
    current_pure=P/'lstm_paired_sampling_20261020/runs/final/iid_zero/equal_average'
    summaries=[];predictions={}
    for row in rows:
        assert not row['qualifies']
        rr=[]
        for o in ev.DEV:
            path=pure/f"runs/final/{row['id']}/equal_average/{o}.npy"
            prediction=ev.load(path)
            rr.append(metrics(y[o:o+289],prediction)/metrics(y[o:o+289],ev.load(current_pure/f'{o}.npy')))
            predictions[path.relative_to(P).as_posix()]=ev.sha(path)
        np.testing.assert_allclose(rr,row['comparisons']['current_pure']['ratios'],rtol=0,atol=1e-12)
        s=ev.summarize_ratios(rr)
        summaries.append(dict(id=row['id'],control=row['diagnostic_only'],current_pure=s,matched_zero=row['comparisons']['matched_zero']))
    prior=ev.read(P/'innovation_round_20261020/final_audit.json')['selected']
    item=prior['official_csv'];assert ev.sha(P/item['path'])==item['sha256']
    csv=pd.read_csv(P/item['path'])
    assert csv.shape==(289,218) and csv.columns[1:].tolist()==ev.Data().columns and not csv.isna().any().any()
    values=csv.iloc[:,1:].to_numpy(float)
    assert np.isfinite(values).all() and (values>=0).all()
    np.testing.assert_allclose(values,ev.load(ev.BASE/'1728.npy'),rtol=2e-15,atol=1e-8)
    binding={}
    for folder in ['foundation_coordinates_20261022','foundation_composition_20261022','representation_joint_20261022','lstm_bottleneck_20261022']:
        for name in ['protocol.json','runs/frozen.json']:
            path=P/folder/name;binding[path.relative_to(P).as_posix()]=ev.sha(path)
    ev.write(R/'global_frozen.json',dict(confirmation_authorized=False,reason='All branches have empty DEV selections.',files=binding,selected=[]))
    ev.write(R/'final_audit.json',dict(passed=True,hybrid_upgraded=False,pure_lstm_upgraded=False,
        retained_candidate=prior['name'],incremental_retained_hybrid_gain_percent=0.,
        retained_cumulative_gain_percent=prior['target']['all']['mean_gain_percent'],
        retained_result_is_previous_round=True,official_csv=item,fusion_fits=sum(b['fits'] for b in fusion['branches']),
        fusion_predictions=sum(b['fits']*3 for b in fusion['branches']),new_native_predictions=15,
        pure_lstm=dict(train_runs=18,checkpoint_count=36,selected=[],rows=summaries,independently_verified_ensemble_predictions=12),
        new_confirmation_scoring=False,historical_exploration=True,blind_test=False,official_submission=False,
        files=binding,pure_prediction_sha256=predictions,fusion_audit_sha256=ev.sha(R/'fusion_audit.json'),
        pure_audit_sha256=ev.sha(pure/'runs/audit_cuda.json'),close_source_sha256=ev.sha(__file__)))
    print('EMPTY_ROUND_CLOSED; current recommendation retained.')

if __name__=='__main__':main()
