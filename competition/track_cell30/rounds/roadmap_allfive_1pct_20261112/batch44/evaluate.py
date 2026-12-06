import sys,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('spatial44_decode',HERE.parent/'batch23/evaluate.py');decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if (HERE/'selection.json').exists():raise FileExistsError('Selection already frozen')
    assert read(HERE/'TERMINAL.json')['status']=='complete'
    bank={};packed={};evidence={}
    for o in (861,1150):
        path=HERE/'trained'/f'{o}_303.npz';meta=read(path.with_suffix('.json'))
        assert meta['output_sha256']==sha(path) and meta['input_sha256']==sha(HERE/'inputs'/f'{o}.npz')
        assert meta['target_count']==303 and meta['effective_group_size']==305 and meta['actual_forward_calls'][0]['group_counts']==[305]
        assert meta['frozen_weights'] and not meta['future_target_truth_used']
        with np.load(HERE/'trained'/f'{o}_303_prepared.npz') as current,np.load(HERE.parent/'batch33/trained'/f'{o}_30_prepared.npz') as old:
            np.testing.assert_array_equal(current['context'][:30],old['context'][:30])
            np.testing.assert_array_equal(current['context'][-2:],old['context'][-2:])
            np.testing.assert_array_equal(current['future_covariates'][-2:],old['future_covariates'][-2:])
            assert np.isnan(current['future_covariates'][:303]).all()
        with np.load(path) as f:
            assert f['raw_quantiles'].shape==(21,289,303)
            raw=f['raw_quantiles'][...,:30];levels=f['levels'];support=np.sort(np.maximum(raw,0),axis=0)
            mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
            action=decoder.decode(raw,(mass*support).sum(0),levels).astype(float)
        if o==861:
            with np.load(HERE/'repeat/trained/861_303.npz') as repeated,np.load(path) as first:
                np.testing.assert_array_equal(first['raw_quantiles'],repeated['raw_quantiles'])
        p=prior.t.load_base(o);d=np.clip(action-p[...,None],-.15*p[...,None],.15*p[...,None])
        bank[o]=d;packed[str(o)]=d
        evidence[str(o)]={'Cell30_and_known_clock_prepared_bitwise_equal33':True,'actual_group_count':305,
            'unknown_future_grid_and_cell_allNaN':True,'full_raw_grid_forecasts_not_scored':True}
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0,nrows=1149)
    fit=prior.fit(frame,bank);control=read(HERE.parent/'batch33/selection.json')['arms']['joint30']['min_fit_gain_pct']
    increment=fit['min_fit_gain_pct']-control
    eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    write(HERE/'selection.json',{'arms':{'spatial_grid_history':fit},'frozen33_joint30_control_minFIT_gain_pct':control,
        'spatial_increment_pp':increment,'matched_input_evidence':evidence,'eligible_before1439':eligible,
        'chosen_before1439':'spatial_grid_history' if eligible else None,'selection_frozen':True,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print({'minFIT_gain_pct':fit['min_fit_gain_pct'],'increment_pp':increment,'eligible':eligible},flush=True)
if __name__=='__main__':main()
