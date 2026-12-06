"""Evaluate only fixed300-step adapters from the registered canonical replay."""
import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'repair01'
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('lora34_decode',HERE.parent/'batch23/evaluate.py');decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(HERE/'TERMINAL.json')['status']=='failed','Original interface failure must stay unchanged'
    assert read(SOURCE/'TERMINAL.json')['status']=='complete'
    repair=read(SOURCE/'NUMERICAL_REPAIR.json');assert sha(SOURCE/'run_remote.py')==repair['corrected_worker_sha256']
    assert sha(HERE/'run_remote.py')==repair['original_worker_sha256']
    assert read(SOURCE/'smoke/SMOKE.json')['status']=='passed' and read(SOURCE/'smoke/SMOKE.json')['two_independent_reloads_bitwise_equal']
    assert read(SOURCE/'smoke/LEARNING_IDENTITY.json')['adapter_tensors_bitwise_identical_to_original_smoke']
    banks={'target30':{},'pooled217':{}};packed={};metadata={};transforms={}
    for o in (861,1150):
        p=prior.t.load_base(o)
        for arm,n in (('target30',30),('pooled217',217)):
            path=SOURCE/'trained'/f'{o}_{arm}.npz';meta=read(path.with_suffix('.json'));assert meta['origin']==o and meta['steps']==300 and meta['seed']==1903
            assert sha(path)==meta['output_sha256'] and sha(SOURCE/'inputs'/f'{o}.npz')==meta['input_sha256']
            assert sha(SOURCE/meta['adapter_path']/'adapter_model.safetensors')==meta['adapter_sha256']
            assert meta['no_current_forecast_truth_used'] and meta['no_new_sunday_access'] and meta['only_LoRA_trained']
            train=read(SOURCE/'models'/str(o)/arm/'fit.json');assert train['steps']==300 and train['target_count']==n
            assert max(r['maximum_target_original'] for r in train['draws'])<=o-1
            params=read(SOURCE/'models'/str(o)/arm/'trainable_parameters.json');assert params['base_weights_frozen'] and all('lora_' in k for k in params['names'])
            metadata[f'{o}_{arm}']={'adapter_sha256':meta['adapter_sha256'],'trainable_parameters':params['trainable'],'fit_seconds':train['seconds'],
                'maximum_actual_training_label_original':max(r['maximum_target_original'] for r in train['draws']),'actual_target_count':n}
            with np.load(path,allow_pickle=False) as f:
                full=f['raw_quantiles'];assert full.shape==(21,289,n) and np.isfinite(full).all();raw=full[...,:30];levels=f['levels']
                assert int((full<0).sum())==meta['raw_negative_values'] and int((np.diff(full,axis=0)<0).sum())==meta['raw_out_of_order_pairs']
                support=np.sort(np.maximum(raw,0),axis=0);mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
                action=decoder.decode(raw,(mass*support).sum(0),levels).astype(float)
            raw_delta=action-p[...,None];d=np.clip(raw_delta,-.15*p[...,None],.15*p[...,None])
            transforms[f'{o}_{arm}']={'source_component_clip_counts':np.count_nonzero(raw_delta!=d,axis=(0,1)).tolist()}
            banks[arm][o]=d;packed[f'{o}_{arm}']=d
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    fits={a:prior.fit(frame,b) for a,b in banks.items()};frozen=read(HERE.parent/'batch33/selection.json')['arms']
    control_increment=fits['target30']['min_fit_gain_pct']-frozen['joint30']['min_fit_gain_pct']
    main_increment=fits['pooled217']['min_fit_gain_pct']-max(fits['target30']['min_fit_gain_pct'],frozen['joint217']['min_fit_gain_pct'])
    eligible=[]
    if fits['target30']['success'] and fits['target30']['min_fit_gain_pct']>=.1 and control_increment>=.01:eligible.append('target30')
    if all(v['success'] for v in fits.values()) and fits['pooled217']['min_fit_gain_pct']>=.1 and main_increment>=.01:eligible.append('pooled217')
    chosen=max(eligible,key=lambda a:(fits[a]['min_fit_gain_pct'],a=='target30'),default=None)
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    write(dest,{'arms':fits,'control_increment_over_frozen33_pp':control_increment,'pooled_increment_over_matched_and_frozen_pp':main_increment,
        'frozen33_controls':frozen,'chosen_before1439':chosen,'eligible_before1439':chosen is not None,'selection_frozen':True,
        'actual_run':'repair01 canonical FP32 merged, originalruntime failure preserved','four_final_fit_metadata':metadata,'transforms':transforms,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print({a:v['min_fit_gain_pct'] for a,v in fits.items()},'control_increment',control_increment,'main_increment',main_increment,'chosen',chosen,flush=True)
if __name__=='__main__':main()
