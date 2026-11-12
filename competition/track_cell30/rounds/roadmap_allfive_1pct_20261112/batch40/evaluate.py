"""One predeclared paired increment; conditional on39failure, no newtraining."""
import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('paired40_decoder',HERE.parent/'batch23/evaluate.py')
decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def action(path):
    with np.load(path,allow_pickle=False) as f:
        raw=f['raw_quantiles'];levels=f['levels'];assert raw.shape==(21,289,30) and np.isfinite(raw).all()
        support=np.sort(np.maximum(raw,0),axis=0);mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
        return decoder.decode(raw,(mass*support).sum(0),levels).astype(float)
def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    prereg=read(HERE/'PREREGISTRATION.json');assert sha(HERE/'PREDECLARED.json')==prereg['plan_sha256']
    assert prereg['39FIT_selection_absent'] and prereg['39_new_raw_outputs_not_downloaded_or_scored']
    previous=read(HERE.parent/'batch39/selection.json')
    assert not previous['eligible_before1439'] and previous['chosen_before1439'] is None
    assert not previous['late1439_built_or_scored']
    bank={};packed={};source_sha={}
    for o in (861,1150):
        modern=HERE.parent/'batch39/trained'/f'{o}.npz'
        old=HERE.parent/'batch34/repair01/trained'/f'{o}_target30.npz'
        a=read(modern.with_suffix('.json'));b=read(old.with_suffix('.json'))
        assert sha(modern)==a['output_sha256'] and sha(old)==b['output_sha256']
        assert a['matched34_prepared_bitwise'] and a['matched34_cut_draws_equal']
        assert a['steps']==b['steps']==300 and a['seed']==b['seed']==1903
        assert a['input_sha256']==b['input_sha256']
        assert sha(HERE.parent/'batch39/lora_core34.py')==sha(HERE.parent/'batch34/repair01/run_remote.py')
        raw=action(modern)-action(old);p=prior.t.load_base(o);clipped=np.clip(raw,-.15*p[...,None],.15*p[...,None])
        bank[o]=clipped;packed[f'{o}_raw_difference']=raw;packed[f'{o}_paired']=clipped
        source_sha[str(o)]={'new_output_sha256':a['output_sha256'],'matched_old_output_sha256':b['output_sha256'],
            'points_component_clipped':np.count_nonzero(raw!=clipped,axis=(0,1)).tolist()}
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    fit=prior.fit(frame,bank)
    control=max(read(HERE.parent/'batch34/selection.json')['arms']['target30']['min_fit_gain_pct'],
                previous['arms']['sequential_domain']['min_fit_gain_pct'])
    increment=fit['min_fit_gain_pct']-control;eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    write(dest,{'arms':{'paired_public_transfer':fit},'minimum_increment_pp':increment,'frozen_control_minFIT_gain_pct':control,
        'source_sha256':source_sha,'preregistered_before39FIT':True,'matched_local_inputs_draws_and_training':True,
        '39failure_preserved':True,'new_training_or_data_acquisition':False,
        'chosen_before1439':'paired_public_transfer' if eligible else None,'eligible_before1439':eligible,'selection_frozen':True,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print('Pairedpublictransfer',fit['min_fit_gain_pct'],'increment',increment,'eligible',eligible,flush=True)
if __name__=='__main__':main()
