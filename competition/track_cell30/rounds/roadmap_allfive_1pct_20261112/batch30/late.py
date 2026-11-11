"""Freeze protected11 only; new1439error forecast and two causal calibrators."""
import sys,hashlib,importlib.util,shutil
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROAD=HERE.parent
sys.path.insert(0,str(ROAD/'batch07'))
import visible_training as visible
import signed_teacher as prior
from common import ROOT,read,write,prediction,comparison,truth_cases,ORIGINS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def freeze():
    dest=HERE/'FREEZE.json'
    if dest.exists():raise FileExistsError(dest)
    j=read(HERE/'protected.json');assert j['candidate_output_eligible']
    refs=['PREDECLARED.json','fit_inputs.npz','basis.json','protected.json','matched.json','solve.py','prepare.py','late.py',
        '../batch25/FREEZE.json','../batch25/postfreeze/late_basis.npz','../batch27/run.py','../batch29/run_remote.py','../batch29/evaluate.py']
    write(dest,{'arm':'protected','weights':j['weights'],'sources':{p:sha(HERE/p) for p in refs},
        'no_coefficient_or_group_refit_after1439':True,'no_new_sunday_access':True,'previously_exposed_development1439':True,
        'matched_diagnostic_not_eligible_as_fallback':True})

def check():
    j=read(HERE/'FREEZE.json');assert j['arm']=='protected'
    for p,d in j['sources'].items():
        if p=='late.py' and (HERE/'EVALUATION_REPAIR.json').exists():
            repair=read(HERE/'EVALUATION_REPAIR.json');assert d==repair['original_sha256'] and sha(HERE/p)==repair['corrected_sha256']
        else:assert sha(HERE/p)==d,p
    np.testing.assert_array_equal(j['weights'],read(HERE/'protected.json')['weights']);return np.array(j['weights'])

def prepare():
    check();out=HERE/'postfreeze'
    if out.exists():raise FileExistsError(out)
    out.mkdir();frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert sha(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv')=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    nonlinear=module('protected30_pava',ROAD/'batch27/run.py');linear=module('protected30_scalar',ROAD/'batch13/run.py')
    nonlinear.OUT=out/'PAVA';nonlinear.OUT.mkdir();a,am=nonlinear.teachers(1439,frame);b,bm=linear.heads(1439,frame)
    np.savez_compressed(out/'local_heads.npz',PAVA=a,scalar=b['direct'])
    write(out/'local_metadata.json',{'PAVA_max_label':am['max_training_label'],'scalar':bm})
    o=1439;groups=visible.visible_rows(o);yy=[];pp=[];labels=[];sources=[];leads=[]
    for s,rows in groups.items():
        assert s+max(rows)<o;yy.append(prior.t.truth(s,frame)[rows]);pp.append(prior.t.load_base(s)[rows]);labels.extend(s+np.array(rows));sources.extend([s]*len(rows));leads.extend(rows)
    y=np.concatenate(yy);p=np.concatenate(pp);labels=np.array(labels);np.testing.assert_array_equal(labels,np.arange(336,o))
    np.testing.assert_array_equal(y,frame.iloc[46:o-290].to_numpy(float))
    packet=HERE/'inputs/1439.npz';packet.parent.mkdir(exist_ok=True)
    np.savez_compressed(packet,relative_history=np.arcsinh(((y-p)/p)/.15),context_label_rows=labels,
        context_source_origins=np.array(sources),context_source_leads=np.array(leads),reference=prior.t.load_base(o))
    write(packet.with_suffix('.json'),{'origin':o,'maximum_observation_original':o-1,'context_first_original':336,
        'input_sha256':sha(packet),'plan_sha256':sha(HERE/'PREDECLARED.json'),'future_truth_present':False,'no_new_sunday_access':True,
        'legacy_parent_inheritance':True,'source_weekday_sha256':sha(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv')})
    for name in ('frozen_core.py','source_reference.json'):shutil.copyfile(ROAD/'batch29'/name,HERE/name)
    src=(ROAD/'batch29/run_remote.py').read_text(encoding='utf-8');old="for arm in ('absolute','relative'):";assert src.count(old)==1
    src=src.replace(old,"for arm in ('relative',):");(HERE/'run_remote.py').write_text(src,encoding='utf-8')
    write(out/'REMOTE_RECIPE.json',{'original29_worker_sha256':sha(ROAD/'batch29/run_remote.py'),'new_worker_sha256':sha(HERE/'run_remote.py'),
        'only_replacement':{'from':old,'to':"for arm in ('relative',):"},'origin':1439,'new_model_training':False})
    print('Protected11 frozen; built1439 PAVA/scalar and pure past-error packet. No1439score.',flush=True)

def evaluate():
    beta=check();out=HERE/'postfreeze';dest=out/'results.json'
    if dest.exists():raise FileExistsError(dest)
    assert read(HERE/'TERMINAL.json')['status']=='complete';path=HERE/'trained/1439.npz';meta=read(path.with_suffix('.json'))
    assert meta['output_sha256']==sha(path) and meta['input_sha256']==sha(HERE/'inputs/1439.npz') and meta['backbone_frozen'] and meta['no_current_forecast_truth_used']
    decode=module('protected30_decode',ROAD/'batch29/evaluate.py').actions;p=prior.t.load_base(1439);theta=np.array(read(ROAD/'batch25/FREEZE.json')['weights'])
    with np.load(path,allow_pickle=False) as raw,np.load(ROAD/'batch25/postfreeze/late_basis.npz',allow_pickle=False) as old,np.load(out/'local_heads.npz',allow_pickle=False) as local:
        rel=np.clip(decode(raw['relative_quantiles'],p,raw['levels'],'relative')-p[...,None],-.15*p[...,None],.15*p[...,None])
        diff=np.clip(local['PAVA']-local['scalar'],-.15*p[...,None],.15*p[...,None])
        late=np.concatenate([(old['d']@theta)[...,None],rel,diff],axis=-1);late=np.clip(late,-.15*p[...,None],.15*p[...,None])
    bank={1439:late}
    with np.load(HERE/'fit_inputs.npz',allow_pickle=False) as f:
        for o in (861,1150):bank[o]=f[f'{o}_d'].copy()
        groups=f['cell_groups'].copy()
    np.savez_compressed(out/'late_basis.npz',d=late)
    parents={'source':{o:prior.t.load_base(o) for o in ORIGINS},
        'R65':{o:prediction('round65_cell30_seven_family_grand_pareto_20261104',o,'causal_selected') for o in ORIGINS},
        'R81':{o:prediction('round81_cell30_eight_phase_harmonic_bayes_20261104',o,'c30_r81_eight_phase_ultra_mae_rmse') for o in ORIGINS}}
    cases=truth_cases();reports={};packed={};clips={};candidates={}
    for name,base in parents.items():
        candidates[name]={};clips[name]={}
        for o in ORIGINS:
            raw=bank[o]@beta;delta=np.clip(raw,-.15*base[o],.15*base[o]);candidates[name][o]=base[o]+delta
            clips[name][str(o)]=int(np.count_nonzero(raw!=delta));packed[f'{o}_{name}']=candidates[name][o]
        reports[name]=comparison(cases,base,candidates[name])
    own=reports['source'];gate=bool(own['original_per_window_001pct_gate'] and min(own['pooled']['gain_pct'].values())>0 and
        all(min(v['pooled']['gain_pct'].values())>=-1e-10 and all(min(w['gain_pct'].values())>=-1e-10 for w in v['windows'].values()) for name,v in reports.items() if name!='source'))
    from common import scores
    group_reports={}
    for o in ORIGINS:
        group_reports[str(o)]={str(g):(100*(1-scores(cases[o]['y'][:,groups==g],candidates['source'][o][:,groups==g])/scores(cases[o]['y'][:,groups==g],parents['source'][o][:,groups==g]))).tolist() for g in range(3)}
    np.savez_compressed(out/'predictions.npz',**packed)
    write(dest,{'frozen_protected_only':True,'comparisons':reports,'source_group_gain_pct_diagnostic':group_reports,'deployment_clip_counts':clips,
        'performance_gate_pass':gate,'new_late_work':{'PAVA_curves':150,'causal_scalar_estimates':150,'frozen_error_forecast_paths':1,'new_trained_neural_models':0},
        'accepted_upgrade':False,'official_submission':False})
    print({'source1439':own['windows']['1439']['gain_pct'],'source_pooled':own['pooled']['gain_pct'],'performance_gate_pass':gate},flush=True)

if __name__=='__main__':{'freeze':freeze,'prepare':prepare,'evaluate':evaluate}[sys.argv[1]]()
