"""Predeclared R83 refits with adapted Chronos and external classical experts.

All generated outputs live in a new experiment root. Original forecasts and
weights are inputs only. Existing historical dates have already been explored.
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
import pandas as pd

BASE = Path('/ai/aie1903')
OLD = BASE / 'work/r83_reconstruction_v1/competition'
LORA = BASE / 'work/cell30_chronos_lora_v1'
EXT = BASE / 'work/cell30_external_fusion_replay_v1/experiment_v1'
OUT = BASE / 'work/cell30_full_chain_refit_20261106'
R48 = 'round48_cell30_causal_state_20261104'
R83 = 'round83_cell30_sunday16h_upweighted_20261105'
SCRIPTS = 'portal_routes_20261031'
ORIGINS = [336,625,861,1150,1439,1728]
PRIMARY = [861,1150,1439]
VARIANTS = ['control_replay', 'adapted_core', 'adapted_external']
STAGES = [(48,'fit',None),(49,'constrained','plan'),(50,'state_trees','plan'),
 (50,'state_trees','fit'),(52,'five_metric_bayes','plan'),(52,'five_metric_bayes','fit'),
 (54,'ultra_high_gate_bayes','plan'),(54,'ultra_high_gate_bayes','fit'),
 (55,'mae_rmse_regime_quantile','plan'),(55,'mae_rmse_regime_quantile','fit'),
 (56,'fourier_regime_hybrid','plan'),(56,'fourier_regime_hybrid','fit'),
 (57,'dual_regime_fourier_integral','plan'),(57,'dual_regime_fourier_integral','fit'),
 (58,'consensus_tail_booster','plan'),(58,'consensus_tail_booster','fit'),
 (59,'pareto_bridge_and_bound','plan'),(59,'pareto_bridge_and_bound','fit'),
 (60,'gpu_representations','plan'),(60,'gpu_representations','fit'),
 (61,'cell_scale_calibrated_gpu_pareto','plan'),(61,'cell_scale_calibrated_gpu_pareto','fit'),
 (64,'toto2_t0beta_families','plan'),(64,'toto2_t0beta_families','fit'),
 (65,'seven_family_grand_pareto','plan'),(65,'seven_family_grand_pareto','fit'),
 (78,'cell30_diurnal_four_zone',None),(81,'cell30_eight_phase',None),
 (83,'cell30_sunday16h_upweighted',None)]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))

def copy_inputs(src,dst):
    # Copy only named prediction/metadata inputs; never copy host canary files.
    for source in src.rglob('*'):
        if any(p.startswith('.!!!') for p in source.relative_to(src).parts):
            continue
        if source.is_file() and source.suffix in ('.npy','.json','.csv'):
            target=dst/source.relative_to(src)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)

def prepare(variant):
    root=OUT/variant/'competition';scripts=root/SCRIPTS
    (root/'track_cell30/submissions').mkdir(parents=True,exist_ok=True)
    if (OUT/variant/'prepared.json').exists():
        return scripts
    scripts.mkdir(parents=True,exist_ok=True)
    for src in (OLD/SCRIPTS).glob('*.py'):
        shutil.copy2(src,scripts/src.name)
    for name in ['cell_30_train.csv','cell_30_test.csv']:
        dst=scripts/'data/cell30'/name;dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(OLD/SCRIPTS/'data/cell30'/name,dst)
    old48=OLD/R48;new48=root/R48
    shutil.copytree(old48/'gpu',new48/'gpu',dirs_exist_ok=True,ignore=lambda d,n:[x for x in n if x.startswith('.!!!') or Path(x).suffix in ('.pt','.safetensors')])
    shutil.copy2(old48/'plan.json',new48/'plan.json')
    for o in ORIGINS:
        shutil.copy2(old48/f'prefix_{o}.csv',new48/f'prefix_{o}.csv')
    for folder in ['round60_cell30_gpu_representations_20261104','round64_cell30_toto2_t0beta_families_20261104']:
        copy_inputs(OLD/folder/'gpu',root/folder/'gpu')
    audit=[]
    if variant!='control_replay':
        for o in ORIGINS:
            if o==336:
                audit.append(dict(origin=o,action='declared_cold_frozen_fallback'))
                continue
            parts=[];provenance=[]
            for seed in [42,1903]:
                source=LORA/f'predictions/{o}/step300/s{seed}'
                meta=read(source/'complete.json')
                assert meta['max_training_label']<o and meta['future_mutation_equal']
                assert meta['input_sha256']==sha(new48/f'prefix_{o}.csv')
                assert meta['prediction_sha256']==sha(source/'quantiles.npy')
                assert meta['adapter_sha256']==sha(LORA/meta['adapter']/'adapter_model.safetensors')
                q=np.load(source/'quantiles.npy')
                assert q.shape==(9,289,30) and np.isfinite(q).all() and (np.diff(q,axis=0)>=0).all()
                parts.append(q);provenance.append(meta)
            target=new48/f'gpu/foundation/chronos/raw/{o}'
            original_sha=sha(target/'quantiles.npy')
            np.save(target/'quantiles.npy',np.mean(parts,axis=0))
            meta=read(target/'complete.json')
            meta.update(adapted=True,adaptation_steps=300,seed_mean=[42,1903],original_prediction_sha256=original_sha,
                        prediction_sha256=sha(target/'quantiles.npy'),adaptation_provenance=provenance)
            write(target/'complete.json',meta)
            audit.append(dict(replaced_raw_chronos=True,log_chronos_unchanged=True,**meta))
    if variant=='adapted_external':
        plan=read(new48/'plan.json');plan['expert_pool']+=['external_ridge','external_daily']
        plan['experiment_extension']='External pure prefix-only Ridge and daily profile added before all subsequent fits.'
        write(new48/'plan.json',plan)
        helper='''import numpy as np
from pathlib import Path
EXTERNAL=Path('/ai/aie1903/work/cell30_external_fusion_replay_v1/experiment_v1/expert_predictions')
def add_external(experts,origin):
    for name in ['ridge','daily']:
        value=np.load(EXTERNAL/str(origin)/(name+'.npy'))
        assert value.shape==(289,30) and np.isfinite(value).all() and (value>=0).all()
        experts['external_'+name]=value
'''
        (scripts/'external_experts.py').write_text(helper)
        replacements=[('round48_fit.py','        pool[o]=experts;prior=mature(o)','        add_external(experts,o)\n        pool[o]=experts;prior=mature(o)'),
          ('round49_constrained.py',"        pool[o]=np.stack([experts[n] for n in plan['experts']],-1)","        add_external(experts,o)\n        pool[o]=np.stack([experts[n] for n in plan['experts']],-1)"),
          ('round78_cell30_diurnal_four_zone.py',"        pools[o] = np.stack([experts[n] for n in plan48['expert_pool']], -1)","        add_external(experts,o)\n        pools[o] = np.stack([experts[n] for n in plan48['expert_pool']], -1)")]
        for name,old,new in replacements:
            path=scripts/name;text=path.read_text();assert text.count(old)==1
            path.write_text('from external_experts import add_external\n'+text.replace(old,new))
        for o in ORIGINS:
            for expert in ['ridge','daily']:
                audit.append(dict(origin=o,external_expert=expert,sha256=sha(EXT/f'expert_predictions/{o}/{expert}.npy')))
    write(OUT/variant/'prepared.json',dict(variant=variant,inputs=audit,
          original_r83_evaluation_sha256=sha(OLD/R83/'evaluation.json'),
          script_sha256={p.name:sha(p) for p in scripts.glob('*.py')},automatic_submission=False))
    return scripts

def run_variant(variant,state):
    scripts=prepare(variant)
    for number,name,action in STAGES:
        stage=f'r{number}_{name}_{action or "run"}'
        key=variant+'/'+stage
        if key in state['completed']:continue
        state.update(active=key);write(OUT/'execution_state.json',state)
        filename='round48_fit.py' if number==48 else f'round{number}_{name}.py'
        command=[sys.executable,'-u',str(scripts/filename)]+([action] if action else [])
        print('START',key,flush=True);tick=time.monotonic()
        log=OUT/variant/'logs'/f'{stage}.log';log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w') as stream:
            subprocess.run(command,cwd=scripts,stdout=stream,stderr=subprocess.STDOUT,check=True)
        state['completed'].append(key)
        state.setdefault('stage_seconds',{})[key]=round(time.monotonic()-tick,3)
        write(OUT/'execution_state.json',state)
        print('DONE',key,state['stage_seconds'][key],flush=True)

def evaluate():
    sys.path.insert(0,str(OLD/SCRIPTS))
    from round33_protocol import metrics,METRICS
    frame=pd.read_csv(OLD/SCRIPTS/'data/cell30/cell_30_train.csv');y=frame.iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/SCRIPTS/'data/cell30/cell_30_test.csv')
    ps={}
    for variant in VARIANTS:
        folder=OUT/variant/'competition'/R83
        ps[variant]={o:np.load(folder/f'predictions/{o}/c30_r83_sunday16h_grand_pareto.npy') for o in PRIMARY}
        ps[variant][1728]=pd.read_csv(folder/'submissions/cell30_R83_SUNDAY16H_UPWEIGHTED_GRAND_PARETO.csv').iloc[:,1:].to_numpy(float)
    old={o:np.load(OLD/R83/f'predictions/{o}/c30_r83_sunday16h_grand_pareto.npy') for o in PRIMARY}
    old[1728]=pd.read_csv(OLD/R83/'submissions/cell30_R83_SUNDAY16H_UPWEIGHTED_GRAND_PARETO.csv').iloc[:,1:].to_numpy(float)
    control_replay={str(o):float(np.max(abs(ps['control_replay'][o]-old[o]))) for o in [*PRIMARY,1728]}
    assert max(control_replay.values())<=1e-4,control_replay
    ps['previous_lora']={o:np.load(LORA/f'fusion_predictions/{o}/causal_selected.npy') for o in [*PRIMARY,1728]}
    yy=np.concatenate([y[o:o+289] for o in PRIMARY])
    rows=[]
    for variant in ['adapted_core','adapted_external']:
        prediction=np.concatenate([ps[variant][o] for o in PRIMARY]);score=metrics(yy,prediction)
        comparisons={}
        for control in ['control_replay','previous_lora']:
            bs=metrics(yy,np.concatenate([ps[control][o] for o in PRIMARY]))
            windows=[]
            for o in PRIMARY:
                gains=100*(1-metrics(y[o:o+289],ps[variant][o])/metrics(y[o:o+289],ps[control][o]))
                windows.append(dict(origin=o,gains_pct=dict(zip(METRICS,gains.tolist())),improved_count=int((gains>0).sum())))
            comparisons[control]=dict(gains_pct=dict(zip(METRICS,(100*(1-score/bs)).tolist())),
                all_five_improved=bool((score<bs).all()),windows=windows)
        rows.append(dict(variant=variant,metrics=dict(zip(METRICS,score.tolist())),comparisons=comparisons))
        df=template.copy();df.iloc[:,1:]=ps[variant][1728]
        target=OUT/'submissions'/f'CELL30_{variant.upper()}.csv';target.parent.mkdir(parents=True,exist_ok=True)
        df.to_csv(target,index=False,float_format='%.10f')
        checked=pd.read_csv(target)
        assert checked.shape==template.shape and list(checked)==list(template) and checked.iloc[:,0].equals(template.iloc[:,0])
        assert np.isfinite(checked.iloc[:,1:]).all().all() and (checked.iloc[:,1:]>=1).all().all()
    result=dict(rows=rows,control_replay_max_absolute_error=control_replay,
        primary_origins=PRIMARY,weekdays_only=True,history_previously_explored=True,
        independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    write(OUT/'evaluation.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'plan.json').exists():
        write(OUT/'plan.json',dict(date='2026-11-06',variants=VARIANTS,primary_origins=PRIMARY,
          horizon=289,foundation_update='Chronos raw: two seed mean, LoRA v1 300 steps; cold origin336 frozen fallback; all other families fixed',
          training_update='Refit R48 gate/state, R50 trees and downstream R52..R83 calibrations; adapted_external adds prefix Ridge/daily as upstream experts',
          selection='No hyperparameter search; report both predetermined recipes without retrospective winner switching',
          comprehensive_upgrade_gate='All five pooled metrics improve vs BOTH original R83 and previous LoRA; >=2/3 windows improve MAE and RMSE together',
          limitations=['All history previously explored','Primary blocks weekdays only','Official Saturday labels unavailable'],
          original_results_immutable=True,automatic_submission=False,driver_sha256=sha(__file__)))
    state=read(OUT/'execution_state.json') if (OUT/'execution_state.json').exists() else dict(completed=[],status='running')
    try:
        state.update(status='running',error=None)
        for variant in VARIANTS:run_variant(variant,state)
        evaluate()
        state.update(status='complete',active=None)
    except Exception:
        state.update(status='failed',error=traceback.format_exc());raise
    finally:
        write(OUT/'execution_state.json',state)

if __name__=='__main__':main()
