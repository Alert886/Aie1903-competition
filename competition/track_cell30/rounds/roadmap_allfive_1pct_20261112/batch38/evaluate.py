"""Independently check the public screen before any optional private metaFIT."""
import sys,hashlib,importlib.util,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch06'))
import signed_teacher as prior
from common import ROOT,read,write
spec=importlib.util.spec_from_file_location('domain38_decoder',HERE.parent/'batch23/evaluate.py')
decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def public_risk(y,q,levels):
    support=np.sort(np.maximum(q.astype(float),0),axis=0)
    mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
    return [abs(y-support[10]).mean(),np.square(y-(mass*support).sum(0)).mean()]
def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    terminal=read(HERE/'TERMINAL.json');assert terminal['status']=='complete'
    quality=read(HERE/'PUBLIC_DATA_QUALITY.json')
    p=Path(tempfile.gettempdir())/'aie1903-abilene-domain-20261112/public_dataset.npz'
    assert sha(p)==quality['corpus_sha256']
    with np.load(p,allow_pickle=False) as f:series=f['series'];origins=f['validation_origins']
    levels=prior.t.LEVELS if hasattr(prior.t,'LEVELS') else np.array([.01,*[i/20 for i in range(1,20)],.99])
    # Use the known native21level grid, never any private observations to validate the public screen.
    levels=np.array([.01,*[i/20 for i in range(1,20)],.99])
    screen=read(HERE/'trained/PUBLIC_SCREEN.json');risks={}
    with np.load(HERE/'trained/public_forecasts.npz',allow_pickle=False) as f:
        for arm in ('base','domain'):
            risks[arm]=np.array([public_risk(series[int(o):int(o)+289].astype(float),f[f'{arm}_{int(o)}'],levels) for o in origins])
            np.testing.assert_array_equal(risks[arm],np.asarray(screen['risks_mae_mse'][arm]))
    b=risks['base'].mean(0);d=risks['domain'].mean(0);b[1]=np.sqrt(b[1]);d[1]=np.sqrt(d[1]);gain=100*(1-d/b)
    per=100*(1-np.sqrt(risks['domain']/risks['base']));per[:,0]=100*(1-risks['domain'][:,0]/risks['base'][:,0])
    passed=bool(gain.min()>=-1e-10 and per.min()>=-1.)
    assert passed==screen['passed']==terminal['public_gate_pass']
    np.testing.assert_array_equal(gain,np.asarray(screen['pooled_gain_pct']))
    frozen=read(HERE/'trained/ADAPTER_FREEZE.json');adapter=HERE/frozen['adapter_path']/'adapter_model.safetensors'
    assert sha(adapter)==frozen['sha256'] and frozen['steps']==300 and not frozen['public_heldout_scored_yet']
    fitmeta=read(HERE/'models/public_domain/fit.json')
    assert fitmeta['maximum_actual_public_label']<24192 and not fitmeta['private_labels_used'] and not fitmeta['public_heldout_labels_used']
    with np.load(HERE/'smoke/replay_fields.npz',allow_pickle=False) as f:
        np.testing.assert_allclose(f['memory'],f['reload1'],rtol=1e-5,atol=1);np.testing.assert_array_equal(f['reload1'],f['reload2'])
    base_record={'public_screen_passed':passed,'public_pooled_gain_pct_mae_rmse':gain.tolist(),
        'public_worst_perwindow_gain_pct':float(per.min()),'public_screen_independently_reconstructed':True,
        'public_raw_holdout_overlap_disclosed':True,'public_score_targets_disjoint':True,
        'new_private_backbone_training':False,'private_FIT_evaluated':False,'arms':{},
        'chosen_before1439':None,'eligible_before1439':False,'selection_frozen':True,
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False}
    if not passed:
        assert not any((HERE/'trained'/f'{o}.npz').exists() for o in (861,1150))
        write(dest,base_record);print('Publicscreen failed; no privateFIT.',gain.tolist(),float(per.min()),flush=True);return
    banks={};packed={}
    for o in (861,1150):
        path=HERE/'trained'/f'{o}.npz';m=read(path.with_suffix('.json'))
        assert sha(path)==m['output_sha256'] and sha(HERE/'inputs'/f'{o}.npz')==m['input_sha256']
        assert m['adapter_sha256']==frozen['sha256'] and not m['new_private_training'] and not m['new_task_sunday_access'] and not m['future_target_truth_used']
        with np.load(path,allow_pickle=False) as f:
            raw=f['raw_quantiles'];levels=f['levels'];assert raw.shape==(21,289,30) and np.isfinite(raw).all()
            support=np.sort(np.maximum(raw,0),axis=0);mass=np.diff(np.r_[0,(levels[:-1]+levels[1:])/2,1])[:,None,None]
            actions=decoder.decode(raw,(mass*support).sum(0),levels).astype(float)
        p=prior.t.load_base(o);banks[o]=np.clip(actions-p[...,None],-.15*p[...,None],.15*p[...,None]);packed[str(o)]=banks[o]
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    fit=prior.fit(frame,banks);ref=max(read(HERE.parent/'batch33/selection.json')['arms']['joint30']['min_fit_gain_pct'],
        read(HERE.parent/'batch34/selection.json')['arms']['target30']['min_fit_gain_pct'])
    increment=fit['min_fit_gain_pct']-ref;eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and increment>=.01)
    np.savez_compressed(HERE/'fit_heads.npz',**packed)
    write(dest,{**base_record,'arms':{'public_domain':fit},'private_FIT_evaluated':True,'minimum_increment_pp':increment,
        'chosen_before1439':'public_domain' if eligible else None,'eligible_before1439':eligible})
    print('Private public-domain minFIT',fit['min_fit_gain_pct'],'increment',increment,'eligible',eligible,flush=True)
if __name__=='__main__':main()
