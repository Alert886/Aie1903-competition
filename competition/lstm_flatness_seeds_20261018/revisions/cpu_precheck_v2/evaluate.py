"""Fixed three-seed candidate and matched control; selection only from DEV."""
import argparse,dataclasses,json,time
import numpy as np
import seeds as s
a=s.a
KEYS=['MAE','RMSE','MAPE','M3','M6']


def vector(y,p):return np.array([a.metrics(y,p)[k] for k in KEYS])


def describe(r):
    return {'mean_ratio':float(r.mean()),'mean_gain_percent':float((1-r.mean())*100),
            'mean_metric_gain_percent':dict(zip(KEYS,((1-r.mean(0))*100).tolist())),
            'improved_metrics':int((r.mean(0)<1-s.EPS).sum()),'winning_windows':int((r.mean(1)<1-s.EPS).sum()),
            'worst_metric_regression_percent':float((r.max()-1)*100),'ratios':r.tolist()}


def eligible(summary):
    return summary['mean_ratio']<1-s.EPS and summary['improved_metrics']>=4 and summary['winning_windows']>=2 and np.max(summary['ratios'])<=1.02+s.EPS


def register():
    assert not (s.ROOT/'protocol.json').exists();s.old.validate()
    inputs={str(p.relative_to(s.PROJECT)).replace('\\','/'):a.sha(p) for role in s.METHODS for origin in s.DEV for p in s.original_paths(role,origin)}
    p={'created_epoch':time.time(),'purpose':'Separately registered variance test after seeing the old single-seed DEV outcomes; never revises the old empty freeze',
       'development':s.DEV,'confirmation_not_permitted_in_this_stage':s.CONF,'seeds':s.SEEDS,
       'candidate':{'id':'normal_sam005_swa50_step600_three_seed_mean','config':dataclasses.asdict(s.config('candidate',42)),'readout':'swa50','steps':600},
       'diagnostic_control':{'id':'normal_adamw_raw_step600_three_seed_mean','config':dataclasses.asdict(s.config('control',42)),'readout':'raw','steps':600,'eligible':False},
       'candidate_count':1,'diagnostic_control_count':1,'new_training_jobs':12,
       'mean_formula':'np.stack([seed42,seed1903,seed2026]).astype(float64).mean(axis=0); equal prediction average, never average independently initialized parameter tensors',
       'reused_seed42_sha256':inputs,'old_protocol_sha256':a.sha(s.old.ROOT/'protocol.json'),
       'old_empty_freeze_sha256':a.sha(s.old.ROOT/'runs/frozen.json'),
       'training':'Only raw competition prefix; new seeds random initialization. Exact old Model/Bank/loss/optimizer/Averages/sampler/RNG implementations reused read-only. Same 600 optimizer updates, batch windows=4, normal head, width128, lr1e-4, wd.01, dropout.1. No new heads/losses/checkpoints/readout weights.',
       'sam':'rho=.05; unclipped full-parameter gradient L2+1e-12; same batch/dropout twice; exact original parameter copy restoration; second gradient clip1 then AdamW. 600 updates/1200 passes.',
       'swa':'Same trajectory equal weight average of post-update states50,60,...600; 56 states; no cyclic schedule. EMA also updated as in old implementation but never saved/evaluated as a candidate.',
       'control':'normal AdamW raw at600, same initial model/window sampler/dropout per seed and fold,600 updates/600 passes; not a same-forward-backward-cost control. This stage adds no two-pass AdamW2x arm.',
       'seed42_reuse':'Old .pt/.npy/complete.json pinned and read only. Existing predictions enter averaging, never training of new seeds. Old empty freeze remains permanently unchanged.',
       'causal':'Origin-prefix normalization, peers/loss scales; sliding-window seasonal baseline uses only its own cutoff history; 289th step filters visible previous daily phases. New seeds cannot read later traffic for features/training.',
       'references':s.REFS,'reference_dev_hashes':{f'{path}/{o}.npy':a.sha(s.PROJECT/path/f'{o}.npy') for path in s.REFS.values() for o in s.DEV},
       'selection_reference':'bestpure','tolerance':s.EPS,
       'selection':'The only candidate qualifies iff overall ratio<1-1e-8,>=4 metric means<1-1e-8,>=2/3 window means<1-1e-8,and all ratios<=1.02+1e-8. Report all5 if achieved. Freeze at most this one recipe. Control never eligible; pure9/hybrid and individual seed diagnostics never influence eligibility.',
       'stop':'Empty freeze stops immediately. Nonempty freeze requires a new parent authorization before any CONF/1728 generation; no such command is implemented in this stage.',
       'gpu_cap_seconds':1200,'gpu_permission':'Requires separate runs/gpu_authorization.json with parent_authorized true and this protocol SHA after CPU checks',
       'estimated_cost':'12 new DEV trainings plus18 CUDA reload/prefix checks approximately3-5minutes from prior timings; cap20minutes, no need to consume it',
       'limits':'Post-DEV follow-up, not an independently preplanned original test. Historically exposed overlapping windows; no blind-test claim. Seed variability diagnostics with n=3 are descriptive only.',
       'data_fingerprint':a.Data().fingerprint}
    a.write_json(s.ROOT/'protocol.json',p);a.write_json(s.ROOT/'runs/registration.json',{'created_epoch':time.time(),'sources':s.stamp()})
    print(json.dumps({'protocol_sha256':a.sha(s.ROOT/'protocol.json'),'registration_sha256':a.sha(s.ROOT/'runs/registration.json')}))


def select():
    protocol=s.validate();assert not (s.ROOT/'runs/frozen.json').exists()
    for name,h in protocol['reference_dev_hashes'].items():assert a.sha(s.PROJECT/name)==h
    data=a.Data();ys={o:data.values[o:o+289] for o in s.DEV};predictions={};scores={};hashes={};seed_scores={}
    for role in s.METHODS:
        per_origin=[];members={};metadata={};hashes[role]={}
        for o in s.DEV:
            pp=[]
            for seed in s.SEEDS:
                pred,meta,hh=s.load_prediction(role,seed,o);pp.append(pred);hashes[role].update(hh);metadata[(seed,o)]=meta
                members[(seed,o)]=vector(ys[o],pred)
            avg=s.mean_predictions(pp);per_origin.append(avg)
        predictions[role]=per_origin;scores[role]=np.stack([vector(ys[o],p) for o,p in zip(s.DEV,per_origin)])
        seed_scores[role]={str(seed):np.stack([members[(seed,o)] for o in s.DEV]) for seed in s.SEEDS}
        if role=='candidate':candidate_meta=metadata
        else:
            for key in metadata:
                for field in ['initial_state_sha256','sampler_sha256']:
                    assert candidate_meta[key]['identity'][field]==metadata[key]['identity'][field]
    refs={key:np.stack([vector(ys[o],np.load(s.PROJECT/path/f'{o}.npy')) for o in s.DEV]) for key,path in s.REFS.items()}
    rows=[]
    for role in s.METHODS:
        refs_here={**refs,'matched_three_seed_control':scores['control'],'same_recipe_seed42':seed_scores[role]['42']}
        row={'role':role,'id':protocol['candidate' if role=='candidate' else 'diagnostic_control']['id'],'diagnostic_only':role=='control',
             'comparisons':{key:describe(scores[role]/ref) for key,ref in refs_here.items()},'input_hashes':hashes[role],
             'per_seed_diagnostics':{seed:{key:describe(value/ref) for key,ref in refs.items()} for seed,value in seed_scores[role].items()}}
        rows.append(row)
        for o,pred in zip(s.DEV,predictions[role]):
            out=s.ROOT/f'runs/development_mean/{role}/{o}.npy';out.parent.mkdir(parents=True,exist_ok=True);np.save(out,pred)
    chosen=[rows[0]] if eligible(rows[0]['comparisons']['bestpure']) else []
    a.write_json(s.ROOT/'runs/all_dev_results.json',rows)
    a.write_json(s.ROOT/'runs/frozen.json',{'created_epoch':time.time(),'sources':s.stamp(),'development_only':True,'candidates':chosen,
        'ranking':[r['id'] for r in chosen],'control_excluded':True,'requires_new_confirmation_authorization':True,
        'mean_prediction_hashes':{f'runs/development_mean/{role}/{o}.npy':a.sha(s.ROOT/f'runs/development_mean/{role}/{o}.npy') for role in s.METHODS for o in s.DEV}})
    print(json.dumps({'candidate_bestpure':rows[0]['comparisons']['bestpure'],'frozen':[r['id'] for r in chosen]}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['register','select']);args=parser.parse_args();globals()[args.mode]()
