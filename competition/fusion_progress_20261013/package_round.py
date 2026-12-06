"""Validate final artifacts and retain conservative GPU stage accounting."""
from pathlib import Path
import json,sys,platform,zipfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;PARENT=ROOT.parent
sys.path.insert(0,str(PARENT/'lstm_scratch'))
from lstm_lab.core import Data,sha,read_json,write_json

def main():
    data=Data();records=[]
    for path in sorted((ROOT/'runs/final').glob('*.csv')):
        df=pd.read_csv(path,parse_dates=['timestamp']);a=df[data.columns].to_numpy()
        assert df.columns.tolist()==['timestamp',*data.columns] and len(df)==289
        assert np.isfinite(a).all() and (a>=0).all()
        assert pd.DatetimeIndex(df.timestamp).equals(data.timestamps[1728:])
        records.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path),'rows':289,'cell_columns':217,'submitted':False})
    assert len(records)==2
    write_json(ROOT/'runs/final_validation.json',{'records':records,'data':data.fingerprint})
    before=read_json(PARENT/'fusion_review_20261013/runs/aggregate_budget.json')['recorded_cumulative_hours']
    pure=read_json(PARENT/'lstm_pure_refine/runs/budget.json')['charged_seconds']
    times={p.name:read_json(p)['elapsed_seconds'] for p in (ROOT/'runs').glob('bundle_*cuda*.json')}
    times['bridge_cuda_compiled.json']=read_json(ROOT/'runs/bridge_cuda_compiled.json')['elapsed_seconds']
    failure_allowance=90.;other_allowance=60.
    total=before+(pure+sum(times.values())+failure_allowance+other_allowance)/3600
    write_json(ROOT/'runs/aggregate_budget.json',{'previous_hours':before,'pure_training_stage_seconds':pure,
        'successful_inference_stage_seconds':times,'failed_recompile_attempt_conservative_seconds':failure_allowance,
        'other_short_checks_allowance_seconds':other_allowance,'cumulative_hours_with_allowances':total,'limit_hours':48,
        'note':'Conservative GPU-stage wall-time accounting, not GPU utilization integral. New accuracy-first round tracked separately.'})
    write_json(ROOT/'environment.json',{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
        'server_runtime':'Python3.12.15/PyTorch2.11.0+cu128/RTX5090; see prior recorded environment',
        'local_runtime_purpose':'CPU audit and notebook execution'})
    folders=['fusion_mean_next','fusion_online_next','fusion_pure_bridge','fusion_progress_20261013']
    files=[p for folder in folders for p in (PARENT/folder).rglob('*') if p.is_file() and p.suffix not in ['.zip','.pyc'] and p.name!='manifest.json']
    manifest={p.relative_to(PARENT).as_posix():sha(p) for p in files}
    write_json(ROOT/'manifest.json',manifest)
    with zipfile.ZipFile(ROOT/'runs/round_delivery.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[ROOT/'manifest.json']:z.write(p,p.relative_to(PARENT).as_posix())
    print('Validated CSVs:',len(records),'files:',len(files),'cumulative hours:',round(total,4))

if __name__=='__main__':main()
