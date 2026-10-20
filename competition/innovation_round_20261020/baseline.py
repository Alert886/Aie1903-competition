"""Recover the actual retained baseline without altering historical frozen evidence."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'calibration_loadshape_20261018'));import verify as v
e=v.e
BASE=P/'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE'

def main():
    assert not (R/'baseline_registration.json').exists()
    v.m.guard()  # The adopted branch's own complete source/data binding is mandatory.
    assert e.read(P/'calibration_loadshape_20261018/final_audit.json')['source_sha256']==e.sha(P/'calibration_loadshape_20261018/verify.py')
    decision=e.read(P/'calibration_round_20261018/decision.json')
    assert decision['adopted']=='load_shape_balanced_exclude_MAE'
    conf=e.read(P/'calibration_loadshape_20261018/confirmation.json')
    row=next(r for r in conf['rows'] if r['name']==decision['adopted'])
    records={};pred={};maxdiff=0.
    for o in e.ALL+[1728]:
        actual=v.replay(o,row['recipe']);path=BASE/f'{o}.npy'
        record=row['files'][str(o)]
        assert path.exists(),'Restore the original hash-registered array before baseline registration'
        assert e.sha(path)==record['sha256']
        saved=np.load(path,allow_pickle=False);np.testing.assert_allclose(actual,saved,atol=1e-7,rtol=0)
        maxdiff=max(maxdiff,float(abs(actual-saved).max()));pred[o]=saved
        records[str(o)]=dict(path=path.relative_to(P).as_posix(),sha256=e.sha(path))
    oldtarget=v.report(pred,e.ALL,e.B)
    np.testing.assert_allclose(oldtarget['ratios'],row['target']['all']['ratios'],rtol=0,atol=1e-13)
    csv=BASE/'candidate_official.csv';assert e.sha(csv)==row['official_csv']['sha256']
    frame=pd.read_csv(csv,float_precision='round_trip');assert frame.shape==(289,218)
    assert frame.columns.tolist()==['timestamp']+[f'Cell_{i:03}' for i in range(1,218)]
    assert np.max(abs(frame.iloc[:,1:].to_numpy(float)-pred[1728]))<1e-7
    oldfreeze=e.read(P/'calibration_round_20261018/global_frozen.json');missing=[];changed=[]
    for name,h in oldfreeze['files'].items():
        assert not any(part.startswith('.!!!') for part in Path(name).parts)
        path=P/name
        if not path.exists():missing.append(name)
        elif e.sha(path)!=h:changed.append(name)
    assert not any(name.startswith('calibration_loadshape_20261018/') for name in changed),changed
    binding=[Path(__file__),e.TRAIN,P/'calibration_round_20261018/decision.json',
        P/'calibration_loadshape_20261018/confirmation.json',P/'calibration_loadshape_20261018/frozen.json',
        P/'calibration_loadshape_20261018/loadshape.py',P/'calibration_loadshape_20261018/verify.py',
        P/'distribution_shape_20261018/experiment.py']
    result=dict(created_unix=time.time(),current_baseline=BASE.relative_to(P).as_posix(),
        target='At least1% mean relative error decrease versus THIS fixed baseline, not the older objective_blend. >=4 mean metrics,majority6windows,allfoldmetric regression<=2%+1e-8 ratio tolerance.',
        development=e.DEV,confirmation=e.CONF,all=e.ALL,final=1728,
        baseline_predictions=records,baseline_official_csv=dict(path=csv.relative_to(P).as_posix(),sha256=e.sha(csv)),
        original_target_comparison_for_context_only=oldtarget,
        replay_exact=bool(maxdiff==0),replay_max_abs=maxdiff,replay_tolerance=1e-7,canonical_metric_check=True,
        previous_complete_archive_audit_available=not missing and not changed,missing_previous_freeze_files=missing,
        changed_previous_freeze_files=changed,
        files={p.relative_to(P).as_posix():e.sha(p) for p in binding},
        all_history_previously_exposed=True,independent_blind_test=False,official_submission=False)
    e.write(R/'baseline_registration.json',result)
    print('BASELINE_REGISTERED',e.sha(R/'baseline_registration.json'),'REPLAY_EXACT',maxdiff,'MISSING_OLD_FILES',len(missing))
    print('OLD_TARGET_GAIN',oldtarget['mean_gain_percent'])

if __name__=='__main__':main()
