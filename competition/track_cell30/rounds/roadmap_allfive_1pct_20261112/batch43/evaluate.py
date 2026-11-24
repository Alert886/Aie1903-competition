"""Validate and score the learned actions, preserving nativeQ only as a diagnostic."""
import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('action43_native_initializer',HERE.parent/'batch23/evaluate.py')
decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(HERE/'TERMINAL.json')['status']=='complete'
    assert read(HERE/'LABEL_ISOLATION.json')['passed'] and read(HERE/'LABEL_ISOLATION.json')['fixture_is_allowed_past_only']
    assert read(HERE/'smoke/HEAD_GRADIENT.json')['finite_nonzero']
    with np.load(HERE/'smoke/replay_fields.npz',allow_pickle=False) as f:
        for k in ('native_quantiles','point_actions','head_weight','head_bias'):
            np.testing.assert_allclose(f[f'memory_{k}'],f[f'reload1_{k}'],rtol=1e-5,atol=1)
            np.testing.assert_array_equal(f[f'reload1_{k}'],f[f'reload2_{k}'])
    bank={};saved={};evidence={}
    for o in (861,1150):
        path=HERE/'trained'/f'{o}.npz';meta=read(path.with_suffix('.json'))
        assert sha(path)==meta['output_sha256'] and sha(HERE/'inputs'/f'{o}.npz')==meta['input_sha256'] and meta['steps']==300 and meta['seed']==1903
        assert sha(HERE/meta['adapter_path']/'adapter_model.safetensors')==meta['adapter_sha256']
        assert meta['learned_five_actions_actually_saved'] and not meta['new_sunday_access'] and not meta['current_forecast_truth_used']
        assert meta['actual_group_calls']==[{'group_counts':[32],'future_target_rows_all_NaN':True}]
        folder=HERE/'models'/str(o);fit=read(folder/'fit.json');params=read(folder/'trainable_parameters.json')
        assert fit['own_risk_per_action'] and fit['head_and_LoRA_end_to_end'] and max(r['maximum_target_original'] for r in fit['draws'])<o
        assert params['base_weights_frozen'] and params['decision_head_trainable']>0 and params['LoRA_trainable']>0
        peft=read(HERE/meta['adapter_path']/'adapter_config.json');assert 'risk_decision_head' in peft['modules_to_save']
        old=HERE.parent/'batch34/repair01/models'/str(o)/'target30'
        with np.load(folder/'prepared.npz',allow_pickle=False) as a,np.load(old/'prepared.npz',allow_pickle=False) as b:
            prepared_same=all(np.array_equal(a[k],b[k],equal_nan=True) for k in a.files)
        draws_same=fit['draws']==read(old/'fit.json')['draws'];assert prepared_same==meta['matched34_prepared_bitwise'] and draws_same==meta['matched34_cut_draws_equal']
        with np.load(path,allow_pickle=False) as f:fields={k:f[k].copy() for k in f.files}
        with np.load(folder/'head_weights.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(f['weight'],fields['head_weight']);np.testing.assert_array_equal(f['bias'],fields['head_bias'])
        assert np.count_nonzero(fields['head_weight'])>0
        # Independent linear projection; GPU/CPU summation order is bounded by the declared physical replay tolerance.
        latent=fields['query_hidden'];w=fields['head_weight'];b=fields['head_bias']
        logits=(latent@w.T+b).reshape(32,304,5)
        np.testing.assert_allclose(logits,fields['linear_logits'],rtol=1e-5,atol=1e-6)
        q=fields['native_quantiles'];assert q.shape==(32,21,304)
        levels=np.array([.01,*[i/20 for i in range(1,20)],.99]);support=np.sort(np.maximum(q.transpose(1,2,0),0),axis=0)
        mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
        initial=decoder.decode(q.transpose(1,2,0),(mass*support).sum(0),levels).transpose(1,0,2).astype(np.float32)
        np.testing.assert_allclose(initial,fields['baseline_actions'],rtol=1e-5,atol=1)
        np.testing.assert_array_equal(fields['scale'],np.maximum(support[10].T,1))
        raw=fields['baseline_actions']+fields['scale'][...,None]*fields['linear_logits']
        np.testing.assert_array_equal(raw,fields['raw_point_actions']);np.testing.assert_array_equal(np.maximum(raw,0),fields['point_actions'])
        assert int((raw<0).sum())==meta['raw_negative_point_actions']
        actions=fields['point_actions'][:30,:289].transpose(1,0,2).astype(float)
        assert actions.shape==(289,30,5) and np.isfinite(actions).all() and (actions>=0).all()
        changed=int(np.count_nonzero(fields['point_actions'][:30,:289]!=fields['baseline_actions'][:30,:289]));assert changed>0
        p=prior.t.load_base(o);bank[o]=np.clip(actions-p[...,None],-.15*p[...,None],.15*p[...,None]);saved[str(o)]=bank[o]
        evidence[str(o)]={'head_changes_real_decisions':changed,'prepared_matches34':prepared_same,'cut_draws_match34':draws_same,
            'LoRA_trainable_parameters':params['LoRA_trainable'],'decision_head_trainable_parameters':params['decision_head_trainable'],
            'maximum_local_training_label':max(r['maximum_target_original'] for r in fit['draws']),
            'head_checkpoint_matches_actual_used_head_bitwise':True,'linear_projection_max_abs_difference':float(np.max(abs(logits-fields['linear_logits'])))}
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    fit=prior.fit(frame,bank);control=read(HERE.parent/'batch34/selection.json')['arms']['target30']['min_fit_gain_pct']
    increment=fit['min_fit_gain_pct']-control;eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    np.savez_compressed(HERE/'fit_heads.npz',**saved)
    write(dest,{'arms':{'learned_five_actions':fit},'minimum_increment_pp':increment,'frozen34_control_minFIT_gain_pct':control,
        'actual_learned_action_evidence':evidence,'native_quantile_decode_not_used_as_candidate':True,
        'chosen_before1439':'learned_five_actions' if eligible else None,'eligible_before1439':eligible,'selection_frozen':True,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print('Learnedfiveactions',fit['min_fit_gain_pct'],'increment',increment,'eligible',eligible,flush=True)
if __name__=='__main__':main()
