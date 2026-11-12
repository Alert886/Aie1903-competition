import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('sequential39_decoder',HERE.parent/'batch23/evaluate.py')
decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(HERE/'TERMINAL.json')['status']=='complete'
    core=read(HERE/'CORE_REUSE.json');assert sha(HERE/'lora_core34.py')==core['source_sha256']==core['copy_sha256']
    parent=read(HERE/'PUBLIC_PARENT.json');base=read(HERE/'trained/DOMAIN_BASE.json')
    assert base['parent_adapter_sha256']==parent['adapter_sha256'] and base['all_state_tensors_bitwise_reloaded'] and not base['public_training_repeated']
    with np.load(HERE/'smoke/replay_fields.npz',allow_pickle=False) as f:
        np.testing.assert_allclose(f['memory'],f['reload1'],rtol=1e-5,atol=1);np.testing.assert_array_equal(f['reload1'],f['reload2'])
    bank={};saved={};metadata={}
    for o in (861,1150):
        path=HERE/'trained'/f'{o}.npz';m=read(path.with_suffix('.json'));assert m['steps']==300 and m['seed']==1903
        assert sha(path)==m['output_sha256'] and sha(HERE/'inputs'/f'{o}.npz')==m['input_sha256']
        assert sha(HERE/m['adapter_path']/'adapter_model.safetensors')==m['adapter_sha256']
        assert m['initialization_parent_adapter_sha256']==parent['adapter_sha256'] and m['matched34_prepared_bitwise']
        assert not m['new_sunday_access'] and not m['current_forecast_truth_used'] and m['only_new_LoRA_trained']
        fit=read(HERE/'models'/str(o)/'fit.json');assert max(r['maximum_target_original'] for r in fit['draws'])<o
        old=HERE.parent/'batch34/repair01/models'/str(o)/'target30'
        with np.load(old/'prepared.npz',allow_pickle=False) as a,np.load(HERE/'models'/str(o)/'prepared.npz',allow_pickle=False) as b:
            assert all(np.array_equal(a[k],b[k],equal_nan=True) for k in a.files)
        draws_same=read(old/'fit.json')['draws']==fit['draws'];assert draws_same==m['matched34_cut_draws_equal']
        peft=read(HERE/m['adapter_path']/'adapter_config.json')
        assert peft['base_model_name_or_path'].endswith('/roadmap_cell30_batch39_20261112/domain_base')
        params=read(HERE/'models'/str(o)/'trainable_parameters.json');assert params['base_weights_frozen'] and all('lora_' in n for n in params['names'])
        with np.load(path,allow_pickle=False) as f:
            raw=f['raw_quantiles'];levels=f['levels'];assert raw.shape==(21,289,30) and np.isfinite(raw).all()
            support=np.sort(np.maximum(raw,0),axis=0);mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
            actions=decoder.decode(raw,(mass*support).sum(0),levels).astype(float)
        p=prior.t.load_base(o);bank[o]=np.clip(actions-p[...,None],-.15*p[...,None],.15*p[...,None]);saved[str(o)]=bank[o]
        metadata[str(o)]={'adapter_sha256':m['adapter_sha256'],'matched34_prepared_bitwise':True,
            'matched34_cut_draws_equal':draws_same,'local_trainable_parameters':params['trainable'],
            'maximum_actual_local_label':max(r['maximum_target_original'] for r in fit['draws'])}
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    fit=prior.fit(frame,bank);control=max(read(HERE.parent/'batch34/selection.json')['arms']['target30']['min_fit_gain_pct'],
        read(HERE.parent/'batch38/selection.json')['arms']['public_domain']['min_fit_gain_pct'])
    increment=fit['min_fit_gain_pct']-control;eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    np.savez_compressed(HERE/'fit_heads.npz',**saved)
    write(dest,{'arms':{'sequential_domain':fit},'minimum_increment_pp':increment,'frozen_control_minFIT_gain_pct':control,
        'new_public_training_repeated':False,'actual_local_fit_metadata':metadata,
        'chosen_before1439':'sequential_domain' if eligible else None,'eligible_before1439':eligible,'selection_frozen':True,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print('Sequential domain',fit['min_fit_gain_pct'],'increment',increment,'eligible',eligible,flush=True)
if __name__=='__main__':main()
