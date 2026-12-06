"""Frozen39 coefficients; reconstruct missing causal1439 heads, then score once."""
import sys,json,hashlib,importlib.util,shutil
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROAD=HERE.parent
sys.path.insert(0,str(ROAD/'batch01'))
from common import ROOT,read,write,prediction,comparison,truth_cases,ORIGINS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def freeze():
    dest=HERE/'FREEZE.json'
    if dest.exists():raise FileExistsError(dest)
    j=read(HERE/'selection.json');assert j['candidate_output_eligible']
    refs=['PREDECLARED.json','selection.json','fit_inputs.npz','basis.json','prepare.py','solve.py','late.py',
        '../batch13/run.py','../batch22/run.py','../batch24/run_remote.py','../batch24/frozen_core.py']
    write(dest,{'weights':j['weights'],'sources':{p:sha(HERE/p) for p in refs},'target_origin':1439,
        'weights_frozen_before_late_work':True,'no_weight_refit_after_1439':True,'no_new_sunday_access':True,
        'windows_previously_exposed':True,'legacy_inheritance':True})

def check():
    f=read(HERE/'FREEZE.json')
    for p,d in f['sources'].items():assert sha(HERE/p)==d,p
    np.testing.assert_array_equal(f['weights'],read(HERE/'selection.json')['weights'])
    return np.array(f['weights'])

def prepare():
    check();out=HERE/'postfreeze'
    if out.exists():raise FileExistsError(out)
    out.mkdir()
    entity=module('joint25_entity',ROAD/'batch13/run.py');spatial=module('joint25_spatial',ROAD/'batch22/run.py')
    grid=module('joint25_grid',ROAD/'batch16/run.py')
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert sha(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv')=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    e,em=entity.heads(1439,frame)
    spatial.OUT=out/'spatial';spatial.OUT.mkdir();shutil.copyfile(ROAD/'batch22/NUMERICAL_REPAIR.json',spatial.OUT/'NUMERICAL_REPAIR.json')
    ids,first,receipt=grid.mapping(frame);s,sm=spatial.teachers(1439,frame,grid,ids,'own_plus_children')
    np.savez_compressed(out/'local_heads.npz',entity=e['direct'],spatial=s)
    write(out/'local_metadata.json',{'entity':em,'spatial':sm,'mapping':receipt})
    source=ROOT/'track_cell30/rounds/regularized_maximin_20261112/diagnostic/crossseries/inputs/1149.npz'
    meta=read(source.with_suffix('.json'));assert sha(source)==meta['input_sha256']
    assert meta['max_label_weekday']==1148 and meta['sunday_observations_parsed']==0 and not meta['future_truth_present']
    with np.load(source,allow_pickle=False) as f:arrays={k:f[k].copy() for k in ('history','timestamps','future_timestamps','columns')}
    np.testing.assert_array_equal(arrays['history'][:,:30],frame.iloc[:1149].to_numpy(float))
    np.testing.assert_array_equal(arrays['timestamps'],pd.to_datetime(frame.index[:1149]).as_unit('ns').asi8)
    assert arrays['history'].shape==(1149,217) and arrays['future_timestamps'].shape==(289,)
    future=pd.date_range(pd.Timestamp(frame.index[1148])+pd.Timedelta(minutes=5),periods=289,freq='5min').as_unit('ns').asi8
    np.testing.assert_array_equal(arrays['future_timestamps'],future)
    inputs=HERE/'inputs';inputs.mkdir();packet=inputs/'1439.npz';np.savez_compressed(packet,**arrays)
    write(packet.with_suffix('.json'),{'origin':1439,'maximum_observation_original':1438,
        'evaluation_future_truth_present':False,'new_sunday_access':False,'input_sha256':sha(packet),
        'source_packet_sha256':sha(source),'source_metadata_sha256':sha(source.with_suffix('.json')),
        'plan_sha256':sha(HERE/'PREDECLARED.json'),'cache_references':{},
        'new_target_cache_and_aux_encoding':True,'mapping_fitted_through_weekday':287})
    shutil.copyfile(ROAD/'batch24/frozen_core.py',HERE/'frozen_core.py')
    shutil.copyfile(ROAD/'batch24/source_reference.json',HERE/'source_reference.json')
    src=(ROAD/'batch24/run_remote.py').read_text(encoding='utf-8')
    old="with np.load(HERE/'inputs'/f'{o}_target_cache.npz',allow_pickle=False) as f:old={k:f[k].copy() for k in f.files}"
    new="old=core.cache_training(model,history[:,:30],o)"
    assert src.count(old)==1;src=src.replace(old,new)
    old="with np.load(HERE/'inputs'/f'{o}_target_raw.npz',allow_pickle=False) as f:old={k:f[k].copy() for k in f.files}\n    with np.load(HERE/'inputs'/f'{o}_target_trace.npz',allow_pickle=False) as f:initial={k:f[k].copy() for k in f.files if k.startswith('control_')}"
    new="control,control_trace=core.rollout(model,history[:,:30])\n    old={'control_mean':control[...,0].T,'control_quantiles':control[...,1:].transpose(2,1,0)}\n    initial={'control_'+k:v for k,v in control_trace.items()}"
    assert src.count(old)==1;src=src.replace(old,new)
    (HERE/'run_remote.py').write_text(src,encoding='utf-8')
    write(out/'REMOTE_RECIPE.json',{'same24_head_and_population_recipe':True,'origin':1439,
        'target_cache_newly_encoded_instead_of_reused':True,'native_control_newly_computed_instead_of_reused':True,
        'source24_worker_sha256':sha(ROAD/'batch24/run_remote.py'),'new_worker_sha256':sha(HERE/'run_remote.py'),
        'source_core_sha256':sha(HERE/'frozen_core.py'),'weights_not_refit':True,'new_head_parameters':15360})
    print('Frozen39; built causal entity/150child fits and1439prefix packet. No1439 score.',flush=True)

def evaluate():
    weights=check();out=HERE/'postfreeze';dest=out/'results.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(HERE/'TERMINAL.json')['status']=='complete'
    t=module('joint25_t',ROAD/'batch05/train_risk.py');decode=module('joint25_decode',ROAD/'batch23/evaluate.py').decode
    packet=HERE/'trained/1439.npz';meta=read(packet.with_suffix('.json'))
    assert meta['output_sha256']==sha(packet) and meta['input_sha256']==sha(HERE/'inputs/1439.npz')
    assert meta['training_max_label_original']<meta['validation_first_label_original'] and meta['validation_last_label_original']==1438
    assert meta['backbone_frozen'] and meta['no_current_forecast_truth_used']
    with np.load(packet,allow_pickle=False) as raw:
        control=decode(raw['control_quantiles'],raw['control_mean'],raw['levels']).astype(float)
        fitted=decode(raw['fitted_quantiles'],raw['fitted_mean'],raw['levels']).astype(float)
        ref=ROOT/'track_cell30/rounds/regularized_maximin_20261112/diagnostic/aligned/trained/1439.npz'
        with np.load(ref,allow_pickle=False) as old:
            np.testing.assert_array_equal(raw['control_mean'],old['native_mean'])
            np.testing.assert_array_equal(raw['control_quantiles'],old['raw_quantiles'])
    physical=module('joint25_pfn',ROAD/'batch11/evaluate_fit.py').physical
    with np.load(ROAD/'batch20/postfreeze/trained_pfn/1439_32.npz',allow_pickle=False) as n:pfn,_=physical(n,t.load_base(1439))
    with np.load(ROAD/'batch20/postfreeze/lgb_heads.npz',allow_pickle=False) as lgb,np.load(ROAD/'batch02/predictions.npz',allow_pickle=False) as risk,np.load(ROAD/'batch04/predictions.npz',allow_pickle=False) as gates,np.load(ROAD/'batch01/wiring_predictions.npz',allow_pickle=False) as clock,np.load(out/'local_heads.npz',allow_pickle=False) as local:
        p=t.load_base(1439);old81=prediction('round81_cell30_eight_phase_harmonic_bayes_20261104',1439,'c30_r81_eight_phase_ultra_mae_rmse')
        raw=np.concatenate([lgb['visible'],lgb['state'],pfn,
            (risk['1439_E08_mask1m']-risk['1439_control'])[...,None],(risk['1439_E10_mixture']-risk['1439_control'])[...,None],
            (gates['1439_guarded_m1']-p)[...,None],(clock['1439_correct']-old81)[...,None],
            local['entity'],local['spatial'],control-p[...,None],fitted-control],axis=-1)
    assert raw.shape==(289,30,39);d=np.clip(raw,-.15*p[...,None],.15*p[...,None]);bank={1439:d}
    with np.load(HERE/'fit_inputs.npz',allow_pickle=False) as f:
        for o in (861,1150):bank[o]=f[f'{o}_d'].copy()
    np.savez_compressed(out/'late_basis.npz',d=d)
    parents={'source':{o:t.load_base(o) for o in ORIGINS},
        'R65':{o:prediction('round65_cell30_seven_family_grand_pareto_20261104',o,'causal_selected') for o in ORIGINS},
        'R81':{o:prediction('round81_cell30_eight_phase_harmonic_bayes_20261104',o,'c30_r81_eight_phase_ultra_mae_rmse') for o in ORIGINS}}
    cases=truth_cases();reports={};packed={};clips={}
    for name,base in parents.items():
        candidates={};clips[name]={}
        for o in ORIGINS:
            delta=bank[o]@weights;limited=np.clip(delta,-.15*base[o],.15*base[o]);candidates[o]=base[o]+limited
            clips[name][str(o)]=int(np.count_nonzero(delta!=limited));packed[f'{o}_{name}']=candidates[o]
        reports[name]=comparison(cases,base,candidates)
    own=reports['source'];gate=bool(own['original_per_window_001pct_gate'] and min(own['pooled']['gain_pct'].values())>0 and
        all(min(v['pooled']['gain_pct'].values())>=-1e-10 and all(min(w['gain_pct'].values())>=-1e-10 for w in v['windows'].values()) for name,v in reports.items() if name!='source'))
    np.savez_compressed(out/'predictions.npz',**packed)
    write(dest,{'weights_frozen':True,'comparisons':reports,'deployment_clip_counts':clips,'late_component_clip_counts':np.count_nonzero(raw!=d,axis=(0,1)).tolist(),
        'late_head_gate_used':meta['use_head_by_prefix_validation'],'performance_gate_pass':gate,'accepted_upgrade':False,'official_submission':False,
        'new_models_for_late':{'child_ridge_heads':150,'Cisco_small_head':1,'Cisco_backbone_updated':False}})
    print(json.dumps({'source1439':own['windows']['1439']['gain_pct'],'source_pooled':own['pooled']['gain_pct'],'performance_gate_pass':gate},ensure_ascii=False),flush=True)

if __name__=='__main__':{'freeze':freeze,'prepare':prepare,'evaluate':evaluate}[sys.argv[1]]()
