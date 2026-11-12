import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('auxcurriculum42_decoder',HERE.parent/'batch23/evaluate.py')
decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(HERE/'TERMINAL.json')['status']=='complete'
    assert sha(HERE/'lora_core34.py')==read(HERE/'CORE_REUSE.json')['source_sha256']
    with np.load(HERE/'smoke/replay_fields.npz',allow_pickle=False) as f:
        np.testing.assert_allclose(f['memory'],f['reload1'],rtol=1e-5,atol=1);np.testing.assert_array_equal(f['reload1'],f['reload2'])
    bank={};saved={};metadata={}
    for o in (861,1150):
        path=HERE/'trained'/f'{o}.npz';meta=read(path.with_suffix('.json'));assert meta['target_steps']==meta['auxiliary_steps']==300
        assert meta['seed']==1903 and sha(path)==meta['output_sha256'] and sha(HERE/'inputs'/f'{o}.npz')==meta['input_sha256']
        assert not meta['current_forecast_truth_used'] and not meta['new_sunday_access']
        aux=HERE/'models'/str(o)/'auxiliary';target=HERE/'models'/str(o)/'target'
        af=read(aux/'fit.json');tf=read(target/'fit.json');assert af['maximum_actual_label']<o and max(r['maximum_target_original'] for r in tf['draws'])<o
        assert not af['target30_observations_used_in_auxphase'] and af['native_quantile_loss_only'] and af['target_count']==187
        assert sha(aux/'step_300/adapter_model.safetensors')==meta['auxiliary_adapter_sha256']
        assert sha(HERE/meta['adapter_path']/'adapter_model.safetensors')==meta['adapter_sha256']
        warm=read(HERE/'trained'/f'{o}_WARM_BASE.json');assert warm['all_state_tensors_bitwise_reloaded'] and warm['warmbase_sha256']==meta['warmbase_sha256']
        peft=read(HERE/meta['adapter_path']/'adapter_config.json');assert peft['base_model_name_or_path'].endswith(f'/roadmap_cell30_batch42_20261112/warm_base/{o}')
        old=HERE.parent/'batch34/repair01/models'/str(o)/'target30'
        with np.load(aux/'prepared.npz',allow_pickle=False) as a,np.load(target/'prepared.npz',allow_pickle=False) as t,np.load(HERE/'inputs'/f'{o}.npz',allow_pickle=False) as raw,np.load(old/'prepared.npz',allow_pickle=False) as b:
            np.testing.assert_array_equal(a['context'][:187],raw['history'][:,30:217].T.astype(np.float32))
            np.testing.assert_array_equal(a['context'][187:],t['context'][30:])
            assert all(np.array_equal(t[k],b[k],equal_nan=True) for k in t.files)
        same=tf['draws']==read(old/'fit.json')['draws'];assert same==meta['matched34_target_draws_equal']
        for folder in (aux,target):
            params=read(folder/'trainable_parameters.json');assert params['base_weights_frozen'] and all('lora_' in n for n in params['names'])
        with np.load(path,allow_pickle=False) as f:
            q=f['raw_quantiles'];levels=f['levels'];assert q.shape==(21,289,30) and np.isfinite(q).all()
            support=np.sort(np.maximum(q,0),axis=0);mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
            actions=decoder.decode(q,(mass*support).sum(0),levels).astype(float)
        p=prior.t.load_base(o);bank[o]=np.clip(actions-p[...,None],-.15*p[...,None],.15*p[...,None]);saved[str(o)]=bank[o]
        metadata[str(o)]={'target_prepared_matches34':True,'target_draws_match34':same,'auxiliary_draws_equal_target':af['draws']==tf['draws'],
            'maximum_auxiliary_label':af['maximum_actual_label'],'maximum_target_label':max(r['maximum_target_original'] for r in tf['draws']),
            'auxiliary_trainable_parameters':read(aux/'trainable_parameters.json')['trainable'],'target_trainable_parameters':read(target/'trainable_parameters.json')['trainable']}
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    fit=prior.fit(frame,bank);old=read(HERE.parent/'batch34/selection.json')['arms'];control=max(v['min_fit_gain_pct'] for v in old.values())
    increment=fit['min_fit_gain_pct']-control;eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    np.savez_compressed(HERE/'fit_heads.npz',**saved)
    write(dest,{'arms':{'auxiliary_then_target':fit},'minimum_increment_pp':increment,'frozen34_control_minFIT_gain_pct':control,
        'actual_phase_metadata':metadata,'total_budget_larger_than34':True,'chosen_before1439':'auxiliary_then_target' if eligible else None,
        'eligible_before1439':eligible,'selection_frozen':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print('Auxiliarycurriculum',fit['min_fit_gain_pct'],'increment',increment,'eligible',eligible,flush=True)
if __name__=='__main__':main()
