"""Rebuild the fixed joint candidate only after strict FIT qualification."""
import sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
JOINT=HERE.parent/'batch12'
ROAD=HERE.parent
OUT=HERE/'postfreeze'
sys.path.insert(0,str(ROAD/'batch05'))
sys.path.insert(0,str(ROAD/'batch07'))
sys.path.insert(0,str(ROAD/'batch01'))
import train_risk as t
import visible_training as visible
from common import read,write,prediction,comparison,truth_cases,ORIGINS

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def qualified():
    from common import scores
    contract=read(HERE/'CONTRACT.json');path=JOINT/'selection.json';j=read(path)
    assert digest(path)==contract['source_selection_sha256']
    assert digest(JOINT/'fit_inputs.npz')==contract['source_fit_inputs_sha256']
    assert digest(JOINT/'basis.json')==contract['source_basis_sha256']
    assert digest(HERE/'PROTOCOL_REVISION.json')==contract['revision_sha256']
    beta=np.asarray(contract['weights'],float)
    np.testing.assert_array_equal(beta,np.asarray(j['weights'],float))
    assert beta.shape==(19,) and np.isfinite(beta).all() and abs(beta).max()<=.5
    assert not j['fit_success'] and not j['eligible_before1439'] and j['status']=='optimal_inaccurate'
    with np.load(JOINT/'fit_inputs.npz',allow_pickle=False) as f:
        for o in (861,1150):
            y=f[f'{o}_y'];d=f[f'{o}_d'];delta=d@beta
            parents={name:f[f'{o}_{name}'] for name in ('source','R65','R81')}
            bound=.15*np.minimum.reduce(list(parents.values()))
            assert np.max(abs(delta)/bound)<=1+1e-10
            for name,p in parents.items():
                gain=100*(1-scores(y,p+delta)/scores(y,p))
                assert gain.min()>=(.1 if name=='source' else -1e-10)
    assert not j['late1439_built_or_scored']
    return j,path

def prepare():
    j,path=qualified()
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir()
    write(OUT/'FREEZE.json',{'selection_sha256':digest(path),'fit_inputs_sha256':digest(JOINT/'fit_inputs.npz'),
        'weights':j['weights'],'basis':read(JOINT/'basis.json')['names'],'target_origin':1439,
        'selection_before_late_scores':True,'no_new_sunday_access':True,
        'legacy_inheritance':True,'windows_previously_exposed':True})
    frame=pd.read_csv(t.ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    state=module('joint_late_state',ROAD/'batch09/prepare.py')
    visible.OUT=OUT/'visible';state.OUT=OUT/'state'
    a,am=visible.teachers(1439,frame);b,bm=state.teachers(1439,frame)
    np.savez_compressed(OUT/'lgb_heads.npz',visible=a,state=b)
    write(OUT/'teacher_metadata.json',{'visible':am,'state':bm})
    groups=visible.visible_rows(1439);xx=[];yy=[];pp=[];row=[];source=[];cell=[]
    for s,rows in groups.items():
        xx.append(state.state_features(s,frame)[rows,...,:32].reshape(-1,32))
        yy.append(t.truth(s,frame)[rows].ravel());pp.append(t.load_base(s)[rows].ravel())
        row.extend(np.repeat(s+np.array(rows),30));source.extend(np.repeat(s,len(rows)*30));cell.extend(np.tile(np.arange(30),len(rows)))
    x=np.concatenate(xx);y=np.concatenate(yy);p=np.concatenate(pp);row=np.array(row);source=np.array(source);cell=np.array(cell)
    rng=np.random.default_rng(1903)
    idx=np.concatenate([np.sort(rng.choice(np.flatnonzero(cell==k),68,replace=False)) for k in range(30)])
    assert len(np.unique(idx))==2040 and row[idx].max()<1439 and (source[idx]<1439).all()
    inputs=OUT/'inputs';inputs.mkdir();packet=inputs/'1439.npz'
    np.savez_compressed(packet,context32=x[idx],context_target=(y[idx]-p[idx])/1e6,
        context_label_rows=row[idx],context_source_origins=source[idx],context_cells=cell[idx],
        future32=state.state_features(1439,frame)[...,:32],reference=t.load_base(1439),context_indices=idx)
    (OUT/'PREDECLARED.json').write_bytes((ROAD/'batch11/PREDECLARED.json').read_bytes())
    write(packet.with_suffix('.json'),{'origin':1439,'context_rows':2040,'feature_dimensions':[32],
        'min_label':int(row[idx].min()),'max_label':int(row[idx].max()),'current_or_future_truth_present':False,
        'sunday_labels':False,'legacy_parent_inheritance':True,'seed':1903,'target_scale':1e6,
        'packet_sha256':digest(packet),'plan_sha256':digest(OUT/'PREDECLARED.json')})
    src=(ROAD/'batch11/run_remote.py').read_text(encoding='utf-8')
    substitutions={'for o in (861,1150):':'for o in (1439,):','for dimension in (32,44):':'for dimension in (32,):',
        "'four_fits':True":"'one_late_fit':True",'ALL_FOUR_FITS_COMPLETE':'ONE_LATE_FIT_COMPLETE'}
    for old,new in substitutions.items():
        assert src.count(old)==1;src=src.replace(old,new)
    (OUT/'run_remote.py').write_text(src,encoding='utf-8')
    write(OUT/'REMOTE_RECIPE.json',{'same_estimator_recipe':True,'original_script_sha256':digest(ROAD/'batch11/run_remote.py'),
        'replacements':substitutions,'copied_plan_sha256':digest(OUT/'PREDECLARED.json'),'new_script_sha256':digest(OUT/'run_remote.py')})
    print('Frozen joint weights; built two lateLGB banks and causal1439 PFN32 packet. No1439 truth scored.',flush=True)

def evaluate():
    j,path=qualified();freeze=read(OUT/'FREEZE.json')
    assert digest(path)==freeze['selection_sha256'] and digest(JOINT/'fit_inputs.npz')==freeze['fit_inputs_sha256']
    dest=OUT/'results.json'
    if dest.exists():raise FileExistsError(dest)
    nativepath=OUT/'trained_pfn/1439_32.npz';meta=read(nativepath.with_suffix('.json'))
    assert meta['origin']==1439 and meta['dimensions']==32 and not meta['future_truth_scored']
    assert digest(nativepath)==meta['output_sha256'] and digest(OUT/'inputs/1439.npz')==meta['input_sha256']
    physical=module('joint_late_physical',ROAD/'batch11/evaluate_fit.py').physical
    with np.load(nativepath,allow_pickle=False) as n:pfn,_=physical(n,t.load_base(1439))
    with (np.load(OUT/'lgb_heads.npz',allow_pickle=False) as lgb,
         np.load(ROAD/'batch02/predictions.npz',allow_pickle=False) as risk,
         np.load(ROAD/'batch04/predictions.npz',allow_pickle=False) as gates,
         np.load(ROAD/'batch01/wiring_predictions.npz',allow_pickle=False) as clock):
        p=t.load_base(1439);old81=prediction('round81_cell30_eight_phase_harmonic_bayes_20261104',1439,'c30_r81_eight_phase_ultra_mae_rmse')
        raw=np.concatenate([lgb['visible'],lgb['state'],pfn,
            (risk['1439_E08_mask1m']-risk['1439_control'])[...,None],
            (risk['1439_E10_mixture']-risk['1439_control'])[...,None],
            (gates['1439_guarded_m1']-p)[...,None],(clock['1439_correct']-old81)[...,None]],axis=-1)
    assert raw.shape==(289,30,19)
    late=np.clip(raw,-.15*p[...,None],.15*p[...,None]);weights=np.array(freeze['weights']);sources={};ds={1439:late}
    with np.load(JOINT/'fit_inputs.npz',allow_pickle=False) as f:
        for o in (861,1150):ds[o]=f[f'{o}_d'].copy()
    parents={'source':{o:t.load_base(o) for o in ORIGINS},
        'R65':{o:prediction('round65_cell30_seven_family_grand_pareto_20261104',o,'causal_selected') for o in ORIGINS},
        'R81':{o:prediction('round81_cell30_eight_phase_harmonic_bayes_20261104',o,'c30_r81_eight_phase_ultra_mae_rmse') for o in ORIGINS}}
    cases=truth_cases();reports={};clips={};packed={}
    for name,base in parents.items():
        candidate={};clips[name]={}
        for o in ORIGINS:
            rawdelta=ds[o]@weights;delta=np.clip(rawdelta,-.15*base[o],.15*base[o])
            candidate[o]=base[o]+delta;clips[name][str(o)]=int(np.count_nonzero(delta!=rawdelta));packed[f'{o}_{name}']=candidate[o]
        reports[name]=comparison(cases,base,candidate)
    own=reports['source']
    gate=bool(own['original_per_window_001pct_gate'] and min(own['pooled']['gain_pct'].values())>0
        and all(min(r['pooled']['gain_pct'].values())>=-1e-10 and all(min(w['gain_pct'].values())>=-1e-10 for w in r['windows'].values())
            for name,r in reports.items() if name!='source'))
    write(dest,{'frozen_selection_sha256':digest(path),'comparisons':reports,'deployment_clip_counts':clips,
        'late_component_clip_counts':np.count_nonzero(late!=raw,axis=(0,1)).tolist(),
        'performance_gate_pass':gate,'late1439_built_or_scored':True,'accepted_upgrade':False,'official_submission':False})
    np.savez_compressed(OUT/'predictions.npz',**packed)
    print(json.dumps({'source_pooled_gain_pct':own['pooled']['gain_pct'],'source1439_gain_pct':own['windows']['1439']['gain_pct'],
        'performance_gate_pass':gate},ensure_ascii=False),flush=True)

if __name__=='__main__':
    {'prepare':prepare,'evaluate':evaluate}[sys.argv[1]]()
