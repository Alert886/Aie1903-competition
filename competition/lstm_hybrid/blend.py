"""Frozen scratch-LSTM + aligned foundation ensemble. No model training or teacher targets."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'lstm_scratch'
sys.path.insert(0,str(BASE))
from lstm_lab.core import Data,DEV,AUDIT,FINAL,METRICS,metrics,decision,read_json,write_json,sha
WEIGHTS=[0.,.05,.1,.2,.35,.5,.75,1.]

def blend(foundation,lstm,weight,mode):
    if weight==0: return foundation.copy()
    if weight==1: return lstm.copy()
    if mode=='arithmetic': result=(1-weight)*foundation+weight*lstm
    elif mode=='geometric_log1p': result=np.expm1((1-weight)*np.log1p(foundation)+weight*np.log1p(lstm))
    else: raise ValueError(mode)
    if not np.isfinite(result).all() or (result<0).any(): raise ValueError('Invalid mixture')
    return result

def arrays(project,data):
    frozen=read_json(project/'runs/main/frozen.json')
    if frozen['data']!=data.fingerprint: raise ValueError('LSTM data mismatch')
    # A round retaining an earlier model points back to the original immutable artifact.
    if (project/'runs/main/retained_previous.json').exists():
        raise ValueError('Pass the actual retained project, not its evaluation wrapper')
    result={}; provenance={}
    for origin in DEV:
        members=[]
        for member in frozen['members']:
            cfg=member['config']; key=cfg['name']+'_'+hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:10]
            paths=list((project/'runs').glob(f'*/search/{key}/{origin}/prediction.npy'))+list((project/'runs').glob(f'*/replicas/{key}/{origin}/prediction.npy'))
            if len(paths)!=1: raise ValueError(('Ambiguous member',key,origin,paths))
            members.append(np.load(paths[0],allow_pickle=False)); provenance[str(paths[0])]=sha(paths[0])
        result[origin]=np.mean(members,axis=0)
        expected=next(f['scores'] for f in frozen['selected']['folds'] if f['origin']==origin)
        actual=metrics(data.values[origin:origin+289],result[origin])
        np.testing.assert_allclose([actual[k] for k in METRICS],[expected[k] for k in METRICS],rtol=1e-12,atol=1e-8)
    for origin in [AUDIT,FINAL]:
        path=project/f'runs/main/prediction_{origin}.npy'
        result[origin]=np.load(path,allow_pickle=False); provenance[str(path)]=sha(path)
    return frozen,result,provenance

def rank(data,foundation,lstm):
    rows=[]
    for mode in ['arithmetic','geometric_log1p']:
        for weight in WEIGHTS:
            if mode!='arithmetic' and weight in [0.,1.]: continue
            folds=[]
            for origin in DEV:
                score=metrics(data.values[origin:origin+289],blend(foundation[origin],lstm[origin],weight,mode))
                ref=metrics(data.values[origin:origin+289],foundation[origin])
                folds.append({'origin':origin,'scores':score,'reference':ref,'ratios':{k:score[k]/ref[k] for k in METRICS}})
            ratio={k:float(np.mean([f['ratios'][k] for f in folds])) for k in METRICS}
            mean=float(np.mean(list(ratio.values()))); wins=sum(v<1 for v in ratio.values())
            worst=max(v for f in folds for v in f['ratios'].values())
            rows.append({'mode':mode,'lstm_weight':weight,'relative_mean':mean,'mean_metric_ratios':ratio,
                         'wins':wins,'worst_fold_metric_ratio':worst,'eligible':bool(mean<1 and wins>=3 and worst<=1.02),
                         'folds':folds})
    return sorted(rows,key=lambda x:(x['relative_mean'],x['worst_fold_metric_ratio'],x['lstm_weight']))

def run(project,out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'frozen.json').exists(): raise FileExistsError('Use a new output directory')
    data=Data(); refdir=BASE/'runs/main/reference'; refmanifest=read_json(refdir/'manifest.json')
    assert refmanifest['data']==data.fingerprint
    foundation={}; inputs={}
    for origin in [*DEV,AUDIT,FINAL]:
        path=refdir/f'fusion_{origin}.npy'
        assert sha(path)==refmanifest['files'][path.name]
        foundation[origin]=np.load(path,allow_pickle=False); inputs[str(path)]=sha(path)
    f,lstm,provenance=arrays(project,data)
    enhanced=ROOT.parent/'forecast/research_round5_20261012'
    protocol={'registered_at_unix':time.time(),'lstm_project':str(project),'lstm_frozen_sha256':sha(project/'runs/main/frozen.json'),
       'data':data.fingerprint,'code_sha256':sha(__file__),'reference_manifest_sha256':sha(refdir/'manifest.json'),
       'input_hashes':{**inputs,**provenance},'weights':WEIGHTS,'modes':['arithmetic','geometric_log1p'],
       'selection_origins':DEV,'repeated_history_origin':AUDIT,'history_is_exposed':True,
       'gate':'Average five ratios over three development folds <1, >=3 mean metric wins, every fold metric ratio <=1.02; otherwise keep foundation.',
       'latest_foundation_recipe':'Secondary evaluation only: transfer the SAME selected weight/mode to already-frozen LoRA+smooth-clock predictions at 1439 and 1728. No retuning from their exposed audit.',
       'no_lstm_training_or_teacher_predictions':True,'submitted':False}
    write_json(out/'protocol.json',protocol)
    rows=rank(data,foundation,lstm)
    eligible=[r for r in rows if r['eligible']]
    chosen=eligible[0] if eligible else next(r for r in rows if r['lstm_weight']==0)
    # Choosing the weight cannot see the later historical test.
    poisoned=Data(); poisoned.values[AUDIT:]=1e20
    assert rank(poisoned,foundation,lstm)==rows
    write_json(out/'development.json',rows)
    pd.DataFrame([{k:r[k] for k in ['mode','lstm_weight','relative_mean','wins','worst_fold_metric_ratio','eligible']} for r in rows]).to_csv(out/'development.csv',index=False)
    freeze={'protocol_sha256':sha(out/'protocol.json'),'development_sha256':sha(out/'development.json'),
            'selected':chosen,'created_at_unix':time.time(),'selected_without_repeated_history':True,
            'improved_development':bool(eligible),'best_unconstrained':rows[0]}
    write_json(out/'frozen.json',freeze)
    weight=chosen['lstm_weight']; mode=chosen['mode']; y=data.values[AUDIT:AUDIT+289]
    predictions={'aligned_original':foundation[AUDIT],'scratch_lstm':lstm[AUDIT],
                 'original_plus_lstm':blend(foundation[AUDIT],lstm[AUDIT],weight,mode)}
    enhanced_arrays={}
    for origin in [AUDIT,FINAL]:
        record=read_json(enhanced/f'extension/{origin}.json'); path=enhanced/f'extension/{origin}_predictions.npz'
        assert sha(path)==record['prediction_sha256']
        with np.load(path,allow_pickle=False) as bundle:
            np.testing.assert_array_equal(bundle['base'],foundation[origin])
            enhanced_arrays[origin]=bundle['candidate'].copy()
        write_json(out/f'enhanced_provenance_{origin}.json',{'path':str(path),'sha256':sha(path),'source_report_sha256':sha(enhanced/f'extension/{origin}.json'),
                   'aligned_baseline_exactly_equal':True,'weight_transferred_without_retuning':True})
    predictions['latest_lora_smooth']=enhanced_arrays[AUDIT]
    predictions['latest_plus_lstm']=blend(enhanced_arrays[AUDIT],lstm[AUDIT],weight,mode)
    reference=metrics(y,foundation[AUDIT]); latest=metrics(y,enhanced_arrays[AUDIT])
    scores=[]
    for name,prediction in predictions.items():
        np.save(out/f'{name}_{AUDIT}.npy',prediction)
        score=metrics(y,prediction)
        scores.append({'model':name,**score,'relative_mean_vs_original':decision(score,reference)['relative_mean'],
                      'gain_vs_original_percent':100*(1-decision(score,reference)['relative_mean']),
                      'gain_vs_latest_percent':100*(1-decision(score,latest)['relative_mean']),
                      'wins_vs_original':decision(score,reference)['wins'],'passes_vs_original':decision(score,reference)['passes'],
                      'passes_vs_latest':decision(score,latest)['passes']})
    pd.DataFrame(scores).to_csv(out/'historical_comparison.csv',index=False)
    for name,baseline in [('original_plus_lstm',foundation[FINAL]),('latest_plus_lstm',enhanced_arrays[FINAL])]:
        pred=blend(baseline,lstm[FINAL],weight,mode)
        frame=pd.DataFrame(pred,columns=data.columns); frame.insert(0,'timestamp',data.timestamps[FINAL:FINAL+289])
        path=out/f'{name}_candidate.csv'; frame.to_csv(path,index=False)
        check=pd.read_csv(path)
        assert check.shape==(289,218) and check.columns.tolist()==['timestamp',*data.columns]
        np.testing.assert_allclose(check[data.columns].to_numpy(),pred,rtol=1e-14,atol=1e-7)
        write_json(out/f'{name}_candidate_manifest.json',{'sha256':sha(path),'frozen_sha256':sha(out/'frozen.json'),'submitted':False,
                  'role':'Exploratory forecast; weight selected on development using aligned original foundation, fixed transfer to latest if applicable.'})
    a=(foundation[AUDIT]-y).ravel(); b=(lstm[AUDIT]-y).ravel()
    correlation=float(np.corrcoef(a,b)[0,1]); opposite=float(np.mean(a*b<0))
    # Diagnostics only, after selection; these statistics never set weights.
    diagnostics={'signed_error_correlation':correlation,'opposite_error_direction_fraction':opposite,
                 'interpretation':'Repeated-history diagnostics, not fitting inputs.'}
    summary={'selected_mode':mode,'lstm_weight':weight,'improved_development':bool(eligible),
             'development_relative_mean':chosen['relative_mean'],'historical_rows':scores,'error_complementarity':diagnostics,
             'latest_weight_transferred_without_retuning':True,'scratch_lstm_unchanged':True,'history_is_exposed':True,
             'legacy_submission_not_equivalent_to_aligned_baseline':True,'submitted':False}
    write_json(out/'summary.json',summary)
    write_json(out/'verification.json',{'data_and_prediction_hashes_verified':True,'lstm_development_scores_reproduced':True,
        'baseline_matches_referenced_thread_exactly':True,'audit_label_poison_does_not_change_weight':True,
        'candidate_shapes_columns_and_values_verified':True,'source_sha256':sha(__file__),'submitted':False})
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--lstm-project',type=Path,default=ROOT.parent/'lstm_refinement');p.add_argument('--out',type=Path,default=ROOT/'runs/v3')
    args=p.parse_args();run(args.lstm_project.resolve(),args.out.resolve())
