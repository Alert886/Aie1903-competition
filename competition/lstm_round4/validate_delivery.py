"""Validate saved results without training or changing model selection."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import torch
import nbformat
from research.common import ROOT,PREVIOUS,BASE,Data,sha,write_json,read_json,code_hash
from research.experiment import verify
from research.train import predict

data=Data(); out=ROOT/'runs/main'; frozen=verify(data,out)
retained=(out/'retained_previous.json').exists()
owner=PREVIOUS if retained else ROOT
checks={'source_sha256':code_hash(),'frozen_evidence_verified':True,'retained_previous':retained,
        'history_is_exposed':True,'submitted':False,'server_tests_passed':'\nOK' in (ROOT/'tests.log').read_text()}
if not checks['server_tests_passed']: raise ValueError('No passing test run')
for name in ['candidate.csv','candidate_seed42.csv']:
    path=owner/'runs/main'/name
    if not path.exists(): continue
    frame=pd.read_csv(path)
    assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*data.columns]
    values=frame[data.columns].to_numpy()
    assert np.isfinite(values).all() and (values>=0).all()
    assert pd.DatetimeIndex(pd.to_datetime(frame.timestamp)).as_unit('ns').equals(data.timestamps[1728:1728+289].as_unit('ns'))
    checks[name]={'rows':len(frame),'cells':217,'sha256':sha(path),'path':str(path)}
manifest=read_json(owner/'runs/main/candidate_manifest.json')
assert checks['candidate.csv']['sha256']==manifest['sha256']
if not retained:
    torch.set_num_threads(4)
    cpu=[]
    for i in range(len(frozen['members'])):
        checkpoint=out/'final_models/1728'/str(i)/'best.pt'
        actual=predict(data,checkpoint,'cpu')
        expected=np.load(checkpoint.parent/'prediction.npy')
        np.testing.assert_allclose(actual,expected,rtol=2e-4,atol=1)
        cpu.append(actual)
    ensemble=np.mean(cpu,axis=0)
    expected=np.load(out/'prediction_1728.npy')
    np.testing.assert_allclose(ensemble,expected,rtol=2e-4,atol=1)
    checks['cpu_reload']={'members':len(cpu),'max_absolute_difference':float(np.abs(ensemble-expected).max()),'relative_tolerance':2e-4,'absolute_tolerance':1}
else:
    checks['cpu_reload']={'already_verified_in_previous_delivery':True,'previous_checks':str(PREVIOUS/'runs/verification/delivery_checks.json')}
prior=read_json(ROOT/'runs/verification/preserved_inputs.json')
for name in ['lstm_research','lstm_refinement']:
    candidate=ROOT.parent/name/'runs/main/candidate.csv'
    assert sha(candidate)==prior[name]['candidate_sha256']
original=ROOT.parent/'forecast/results/cell_217_candidate.csv'
if original.exists():
    assert sha(original)==prior['original_fusion']['candidate_sha256']
    checks['original_fusion_candidate_unchanged']=True
else: checks['original_fusion_candidate_unchanged']='Original user workspace file is not present in this layout.'
checks['previous_lstm_candidates_unchanged']=True
path=ROOT/'output/jupyter-notebook/round4-results.ipynb'
nb=nbformat.read(path,as_version=4); nbformat.validate(nb)
code=[c for c in nb.cells if c.cell_type=='code']
assert all(c.execution_count is not None for c in code)
assert not any(o.output_type=='error' for c in code for o in c.outputs)
checks['notebook']={'cells':len(nb.cells),'executed_code_cells':len(code),'errors':0}
write_json(ROOT/'runs/verification/delivery_checks.json',checks)
print(json.dumps(checks,ensure_ascii=False,indent=2))
