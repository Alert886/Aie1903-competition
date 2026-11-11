"""Score only four fixed300-step conditional LoRA models, once."""
import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('conditional36_decode',HERE.parent/'batch23/evaluate.py')
decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(HERE/'TERMINAL.json')['status']=='complete'
    smoke=read(HERE/'smoke/SMOKE.json')
    assert smoke['status']=='passed' and smoke['two_reloads_bitwise'] and not smoke['external_FIT_truth_scored']
    reused=read(HERE/'CORE_REUSE.json')
    assert sha(HERE/'lora_core34.py')==reused['source_sha256']==reused['copy_sha256']
    banks={'unknown_future':{},'future_prior':{}};packed={};evidence={}
    for o in (861,1150):
        p=prior.t.load_base(o);input_path=HERE/'inputs'/f'{o}.npz';im=read(input_path.with_suffix('.json'))
        assert sha(input_path)==im['input_sha256'] and sha(HERE/'PREDECLARED.json')==im['plan_sha256']
        with np.load(input_path,allow_pickle=False) as f:
            rows=f['case_label_rows'];valid=rows>=0
            assert rows[valid].max()==o-1 and np.unique(rows[valid]).size==im['unique_training_target_times']
        sampled={}
        for arm in banks:
            path=HERE/'trained'/f'{o}_{arm}.npz';meta=read(path.with_suffix('.json'))
            assert meta['origin']==o and meta['steps']==300 and meta['seed']==1903
            assert sha(path)==meta['output_sha256'] and meta['input_sha256']==im['input_sha256']
            assert sha(HERE/meta['adapter_path']/'adapter_model.safetensors')==meta['adapter_sha256']
            assert meta['only_LoRA_trained'] and not meta['new_sunday_access'] and not meta['current_forecast_truth_used']
            train=read(HERE/'models'/str(o)/arm/'fit.json')
            assert train['steps']==300 and train['actual_group_variates']==63 and train['fixed_cut_only']
            assert train['future_targets_not_in_context_or_covariates'] and train['episode_count']==im['episode_count']
            assert max(r['maximum_actual_training_label_original'] for r in train['draws'])<o
            assert all(r['context_last_original']==r['cut_original']-1 for r in train['draws'])
            sampled[arm]=[r['case_index'] for r in train['draws']]
            params=read(HERE/'models'/str(o)/arm/'trainable_parameters.json')
            assert params['base_weights_frozen'] and all('lora_' in n for n in params['names'])
            with np.load(path,allow_pickle=False) as f:
                raw=f['raw_quantiles'];levels=f['levels'];assert raw.shape==(21,289,30) and np.isfinite(raw).all()
                assert int((raw<0).sum())==meta['raw_negative_values']
                assert int((np.diff(raw,axis=0)<0).sum())==meta['raw_out_of_order_pairs']
                support=np.sort(np.maximum(raw,0),axis=0)
                mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
                action=decoder.decode(raw,(mass*support).sum(0),levels).astype(float)
            d=np.clip(action-p[...,None],-.15*p[...,None],.15*p[...,None])
            banks[arm][o]=d;packed[f'{o}_{arm}']=d
            evidence[f'{o}_{arm}']={'adapter_sha256':meta['adapter_sha256'],'parameters':params['trainable'],
                'fit_seconds':train['seconds'],'sampled_draws':len(train['draws']),
                'unique_training_target_times':im['unique_training_target_times'],
                'maximum_actual_label':max(r['maximum_actual_training_label_original'] for r in train['draws'])}
        assert sampled['unknown_future']==sampled['future_prior'],'Matched arms must sample identical episodes'
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    fits={a:prior.fit(frame,b) for a,b in banks.items()}
    previous=max(read(HERE.parent/'batch34/selection.json')['arms']['target30']['min_fit_gain_pct'],
                 read(HERE.parent/'batch35/selection.json')['arms']['unknown_future']['min_fit_gain_pct'])
    control_increment=fits['unknown_future']['min_fit_gain_pct']-previous
    main_increment=fits['future_prior']['min_fit_gain_pct']-fits['unknown_future']['min_fit_gain_pct']
    eligible=[]
    if fits['unknown_future']['success'] and fits['unknown_future']['min_fit_gain_pct']>=.1 and control_increment>=.01:
        eligible.append('unknown_future')
    if all(v['success'] for v in fits.values()) and fits['future_prior']['min_fit_gain_pct']>=.1 and main_increment>=.01:
        eligible.append('future_prior')
    chosen=max(eligible,key=lambda a:(fits[a]['min_fit_gain_pct'],a=='unknown_future'),default=None)
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    write(dest,{'arms':fits,'trained_control_increment_over_frozen34_35_pp':control_increment,
        'future_prior_increment_over_trained_control_pp':main_increment,'previous_control_minFIT_gain_pct':previous,
        'eligible_before1439':chosen is not None,'chosen_before1439':chosen,'selection_frozen':True,
        'four_final_fit_metadata':evidence,'matched_episode_draw_sequences_equal':True,
        'future_prior_benefit_claimed':chosen=='future_prior','late1439_built_or_scored':False,
        'accepted_upgrade':False,'official_submission':False})
    print({a:v['min_fit_gain_pct'] for a,v in fits.items()},'increments',control_increment,main_increment,'chosen',chosen,flush=True)
if __name__=='__main__':main()
