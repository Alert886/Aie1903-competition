"""Frozen expansion tests. Never ranks candidates using these results."""
from pathlib import Path
import json,subprocess,sys,hashlib,time
import numpy as np
import pandas as pd
from research.common import ROOT,BASE,Data,read_json,write_json,sha,metrics,METRICS
from research.model import Config
from step_experiment import OUT,source_hash,train_steps,CappedBudget,predpath,references
from blend_ops import transform,evaluate

def previous_project(source):
    short,remote={'v3':('lstm_refinement','/root/aie1903_lstm_refinement_20261012'),'v4':('lstm_round4','/root/aie1903_lstm_round4_20261012')}[source]
    p=ROOT.parent/short
    return p if p.exists() else Path(remote)

def previous_prediction(data,source,origin,budget):
    project=previous_project(source);frozen=read_json(project/'runs/main/frozen.json')
    if origin in [1439,1728]:return np.load(project/f'runs/main/prediction_{origin}.npy')
    values=[]
    for i,member in enumerate(frozen['members']):
        cfg=member['config']
        if origin in [720,864,1008]:
            key=cfg['name']+'_'+hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:10]
            paths=list((project/'runs').glob(f'*/search/{key}/{origin}/prediction.npy'))+list((project/'runs').glob(f'*/replicas/{key}/{origin}/prediction.npy'))
            assert len(paths)==1;values.append(np.load(paths[0]));continue
        dest=ROOT/'runs/expansion'/source/str(origin)/str(i);dest.mkdir(parents=True,exist_ok=True)
        cfgpath=dest/'config.json';write_json(cfgpath,cfg)
        code="from pathlib import Path; import sys; from research.common import Data,read_json; from research.model import Config; from research.train import train; train(Data(),Config(**read_json(sys.argv[1])),int(sys.argv[2]),Path(sys.argv[3]),'cuda',int(sys.argv[4]),fixed=True)"
        budget.check()
        subprocess.run([sys.executable,'-c',code,str(cfgpath),str(origin),str(dest),str(member['epochs'])],cwd=project,check=True)
        values.append(np.load(dest/'prediction.npy'))
    return np.mean(values,axis=0)

def bootstrap(y,f,p,repetitions=2000,block=24):
    # Paired circular blocks preserve within-hour order and cross-cell dependence.
    def sufficient(pred):
        e=np.abs(pred-y);cols=[e.sum(1),(e**2).sum(1),(e/y).sum(1)]
        for threshold in [3e5,1e6]:
            mask=y>=threshold;cols.extend([((e/y)*mask).sum(1),mask.sum(1)])
        return np.column_stack(cols)
    rng=np.random.default_rng(20261012);n=len(y)
    starts=rng.integers(0,n,(repetitions,int(np.ceil(n/block))))
    indices=((starts[:,:,None]+np.arange(block))%n).reshape(repetitions,-1)[:,:n]
    def calculate(pred):
        total=sufficient(pred)[indices].sum(1);count=y.size
        return np.column_stack([total[:,0]/count,np.sqrt(total[:,1]/count),100*total[:,2]/count,
            100*total[:,3]/np.maximum(total[:,4],1),100*total[:,5]/np.maximum(total[:,6],1)])
    gain=100*(1-(calculate(p)/calculate(f)).mean(1))
    return {'replications':repetitions,'block_points':block,'mean_gain_percent_ci95':np.quantile(gain,[.025,.975]).tolist(),
        'resample_positive_fraction':float(np.mean(gain>0)),
        'caveat':'Descriptive paired time-block bootstrap on exposed data; not independent days or protection against model-selection bias.'}

def main():
    frozen=read_json(OUT/'frozen.json');assert frozen['source_sha256']==source_hash()
    for p,h in frozen['evidence'].items():assert sha(ROOT/p)==h,p
    data=Data();assert frozen['data']==data.fingerprint
    selected=frozen['selected'];out=ROOT/'runs/final';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():raise FileExistsError('Final evaluation immutable')
    # Register the unchanged selection before accessing any expansion labels.
    write_json(out/'registration.json',{'frozen_sha256':sha(OUT/'frozen.json'),'code_sha256':sha(__file__),
        'origins':[576,1152,1439,1728],'enhanced_forecast_origins':[576,864,1152,1439,1728],
        'same_mode_and_weight_for_every_origin':True,'no_reselection':True,'timestamp':time.time()})
    origins=[576,720,864,1008,1152,1439,1728];lstm={};foundation=references(data,origins)
    with CappedBudget('final') as budget:
        for origin in origins:
            if selected['source']=='steps':
                values=[]
                for seed in selected['seeds']:
                    cfg=Config(**{**selected['config'],'seed':seed})
                    if origin not in [720,864,1008]:train_steps(data,cfg,origin,[selected['steps']],budget)
                    values.append(np.load(predpath(cfg,origin,selected['steps'])))
                lstm[origin]=np.mean(values,axis=0)
            else:lstm[origin]=previous_prediction(data,selected['source'],origin,budget)
            np.save(out/f'lstm_{origin}.npy',lstm[origin])
    rows=[];intervals=[]
    for reference_name in ['aligned_original','enhanced_frozen']:
        for origin in origins:
            if reference_name=='enhanced_frozen':
                path=ROOT/'runs/enhanced'/f'{origin}.npy'
                if not path.exists():continue
                assert sha(path)==read_json(path.with_suffix('.json'))['prediction_sha256'];f=np.load(path)
            else:f=foundation[origin]
            p=transform(f,lstm[origin],selected['mode'],selected['weight']);np.save(out/f'{reference_name}_hybrid_{origin}.npy',p)
            if origin==1728:
                frame=pd.DataFrame(p,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[origin:origin+289])
                assert np.isfinite(p).all() and (p>=0).all() and frame.shape==(289,218)
                dest=out/f'{reference_name}_candidate.csv';frame.to_csv(dest,index=False)
                write_json(dest.with_suffix('.json'),{'sha256':sha(dest),'frozen_sha256':sha(OUT/'frozen.json'),'submitted':False})
                continue
            result=evaluate(data,{origin:f},{origin:lstm[origin]},selected['mode'],selected['weight'],[origin])['folds'][0]
            role='selection' if origin in [720,864,1008] else 'expansion' if origin in [576,1152] else 'exposed_stress'
            rows.append({'reference':reference_name,'origin':origin,'role':role,'mean_gain_percent':100*(1-result['relative_mean']),
                'wins':result['wins'],'passes':result['passes'],
                **{k+'_gain_percent':100*(1-result['scores'][k]/result['reference'][k]) for k in METRICS},'scores':result['scores'],'reference_scores':result['reference']})
            intervals.append({'reference':reference_name,'origin':origin,**bootstrap(data.values[origin:origin+289],f,p)})
    write_json(out/'scores.json',rows);write_json(out/'bootstrap.json',intervals)
    pd.DataFrame([{k:v for k,v in r.items() if k not in ['scores','reference_scores']} for r in rows]).to_csv(out/'scores.csv',index=False)
    result={'selected':selected,'all_six_original_intervals_pass':all(r['passes'] for r in rows if r['reference']=='aligned_original'),
        'both_expansion_intervals_pass':all(r['passes'] for r in rows if r['reference']=='aligned_original' and r['role']=='expansion'),
        'all_available_enhanced_intervals_pass':all(r['passes'] for r in rows if r['reference']=='enhanced_frozen'),
        'known_history_only':True,'submitted':False,'new_gpu_stage_seconds':sum(read_json(BASE/'runs/main/budget.json')['charged_seconds'].values())-read_json(ROOT/'runs/budget_start.json')['charged_seconds']}
    write_json(out/'complete.json',result);print(pd.DataFrame([{k:v for k,v in r.items() if k not in ['scores','reference_scores']} for r in rows]).to_string(index=False),flush=True)
    print('FINAL_COMPLETE',json.dumps({k:v for k,v in result.items() if k!='selected'}),flush=True)

if __name__=='__main__':main()
