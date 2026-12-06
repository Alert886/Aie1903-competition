"""Predeclared paired5-head FIT; never select using1439."""
import sys,importlib.util,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(HERE/'TERMINAL.json')['status']=='complete'
    spec=importlib.util.spec_from_file_location('direct26_control_decode',HERE.parent/'batch23/evaluate.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    banks={'joint':{},'role':{}};metadata={};packed={}
    for o in (861,1150):
        path=HERE/'trained'/f'{o}.npz';meta=read(path.with_suffix('.json'));assert sha(path)==meta['output_sha256']
        assert sha(HERE/'inputs'/f'{o}.npz')==meta['input_sha256'] and meta['backbone_frozen'] and meta['no_current_forecast_truth_used']
        assert sha(HERE/'run_remote.py')==meta['script_sha256'];metadata[str(o)]=meta
        for arm,r in meta['arms'].items():assert r['training_max_label_original']<r['validation_first_label_original'] and r['validation_last_label_original']==o-1
        with np.load(path,allow_pickle=False) as f:
            with np.load(HERE.parent/'batch24/inputs'/f'{o}_target_raw.npz',allow_pickle=False) as check:
                control=m.decode(check['control_quantiles'],check['control_mean'],check['levels']).astype(float)
                np.testing.assert_array_equal(f['control'],control)
            base=prior.t.load_base(o)
            for arm in banks:
                raw=f[arm]-f['control'];banks[arm][o]=np.clip(raw,-.15*base[...,None],.15*base[...,None]);packed[f'{o}_{arm}']=banks[arm][o]
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    fits={name:prior.fit(frame,bank) for name,bank in banks.items()};increment=fits['role']['min_fit_gain_pct']-fits['joint']['min_fit_gain_pct']
    eligible=[a for a,v in fits.items() if v['success'] and v['min_fit_gain_pct']>=.1 and (a=='joint' or increment>=.01)]
    chosen=max(eligible,key=lambda a:fits[a]['min_fit_gain_pct'],default=None)
    write(dest,{'arms':fits,'role_increment_pp':increment,'chosen_before1439':chosen,'eligible_before1439':chosen is not None,
        'prefix_training':metadata,'paired_residual_before_source_clip':True,'selection_frozen':True,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    print({name:{'minFIT_gain_pct':v['min_fit_gain_pct'],'fit_success':v['success']} for name,v in fits.items()},flush=True)
    print('Frozen choice',chosen,'role increment',increment,flush=True)
if __name__=='__main__':main()
