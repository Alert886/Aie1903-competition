"""Pure-reference-only fixed DEV selection; external predictions never read."""
import argparse,copy,dataclasses,json,time
import numpy as np
import runner as r
a=r.a;KEYS=['MAE','RMSE','MAPE','M3','M6']


def vec(y,p):
    values=a.metrics(y,p);return np.array([values[k] for k in KEYS])


def describe(x):
    return {'mean_ratio':float(x.mean()),'mean_gain_percent':float(100*(1-x.mean())),
            'mean_metric_gain_percent':dict(zip(KEYS,(100*(1-x.mean(0))).tolist())),
            'improved_metrics':int((x.mean(0)<1-r.EPS).sum()),'winning_windows':int((x.mean(1)<1-r.EPS).sum()),
            'worst_metric_regression_percent':float(100*(x.max()-1)),'ratios':x.tolist()}


def eligible(row):
    v=row['comparisons']['bestpure']
    return not row['diagnostic_only'] and v['mean_ratio']<1-r.EPS and v['improved_metrics']>=4 and v['winning_windows']>=2 and np.max(v['ratios'])<=1.02+r.EPS


def register():
    assert not (r.ROOT/'protocol.json').exists();r.previous.validate()
    p=a.read_json(r.ROOT/'protocol_draft.json');p.update(status='Registered fixed DEV experiment; GPU requires separate authorization after CPU checks',
        created_epoch=time.time(),configs=[dataclasses.asdict(c) for c in r.configurations()],data_fingerprint=a.Data().fingerprint,
        references=r.REFS,reference_dev_hashes={f'{path}/{o}.npy':a.sha(r.PROJECT/path/f'{o}.npy') for path in r.REFS.values() for o in r.DEV},
        draft_sha256=a.sha(r.ROOT/'protocol_draft.json'),numerical_ratio_tolerance=r.EPS,
        batch_organization='Four temporal origins per optimizer step; every sample contains all217 cells in canonical column order; PCA and residual projection never use a partial cell subset',
        regularizer_normalization='Orthogonal209 dimensions, isotropic217; visible-label coverage weights identical; both penalties dimensionless. Same rank8 cache is available to all arms, only training objective differs.',
        inference='Original normal LSTM inference exactly, no PCA or postprediction adjustment; no new weights/downloads/data.')
    a.write_json(r.ROOT/'protocol.json',p);a.write_json(r.ROOT/'runs/registration.json',{'created_epoch':time.time(),'sources':r.stamp()})
    print(json.dumps({'protocol_sha256':a.sha(r.ROOT/'protocol.json'),'registration_sha256':a.sha(r.ROOT/'runs/registration.json')}))


def select():
    p=r.validate();assert not (r.ROOT/'runs/frozen.json').exists()
    for name,h in p['reference_dev_hashes'].items():assert a.sha(r.PROJECT/name)==h
    data=a.Data();truth={o:data.values[o:o+289] for o in r.DEV};scores={};seed_scores={};predictions={};hashes={};metadata={}
    for cfg in r.configurations():
        for step in r.STEPS:
            key=(cfg.name,step);values=[];seed_scores[key]={seed:[] for seed in r.SEEDS};hashes[key]={}
            for origin in r.DEV:
                members=[]
                for seed in r.SEEDS:
                    item=copy.deepcopy(cfg);item.seed=seed;pred,meta,h=r.load(item,origin,step)
                    members.append(pred);seed_scores[key][seed].append(vec(truth[origin],pred));hashes[key].update(h);metadata[(cfg.name,seed,origin)]=meta
                values.append(np.stack(members).astype(np.float64).mean(0))
            predictions[key]=values;scores[key]=np.stack([vec(truth[o],v) for o,v in zip(r.DEV,values)])
            seed_scores[key]={seed:np.stack(v) for seed,v in seed_scores[key].items()}
    for cfg in r.configurations():
        for seed in r.SEEDS:
            for origin in r.DEV:
                current=metadata[(cfg.name,seed,origin)]['identity'];base=metadata[('none',seed,origin)]['identity']
                for key in ['initial_state_sha256','sampler_sha256','feature_cache_sha256']:assert current[key]==base[key]
    refs={name:np.stack([vec(truth[o],np.load(r.PROJECT/path/f'{o}.npy',allow_pickle=False)) for o in r.DEV]) for name,path in r.REFS.items()}
    rows=[]
    for cfg in r.configurations():
        for step in r.STEPS:
            key=(cfg.name,step);iso='none' if cfg.strength==0 else f'isotropic_{str(cfg.strength).replace(".","p")}'
            comparisons={**refs,'matched_no_regularizer':scores[('none',step)],'matched_isotropic':scores[(iso,step)],'same_recipe_seed42':seed_scores[key][42]}
            identifier=f'{cfg.name}_step{step}_three_seed_mean'
            row={'id':identifier,'config':dataclasses.asdict(cfg),'steps':step,'diagnostic_only':cfg.diagnostic_only,
                 'comparisons':{name:describe(scores[key]/reference) for name,reference in comparisons.items()},'input_hashes':hashes[key],
                 'per_seed_pure_references':{str(seed):{name:describe(value/ref) for name,ref in refs.items()} for seed,value in seed_scores[key].items()}}
            rows.append(row)
            for origin,value in zip(r.DEV,predictions[key]):
                out=r.ROOT/f'runs/development_mean/{identifier}/{origin}.npy';out.parent.mkdir(parents=True,exist_ok=True);np.save(out,value)
    assert len(rows)==10 and sum(not x['diagnostic_only'] for x in rows)==4
    ranking=sorted([x for x in rows if eligible(x)],key=lambda x:(x['comparisons']['bestpure']['improved_metrics']!=5,x['comparisons']['bestpure']['mean_ratio'],x['comparisons']['bestpure']['worst_metric_regression_percent'],x['steps'],x['id']))
    chosen=ranking[:1]
    a.write_json(r.ROOT/'runs/all_dev_results.json',rows)
    a.write_json(r.ROOT/'runs/frozen.json',{'created_epoch':time.time(),'sources':r.stamp(),'development_only':True,'ranking':[x['id'] for x in ranking],
        'candidates':chosen,'diagnostic_controls_excluded':True,'requires_parent_confirmation_authorization':True,
        'mean_prediction_hashes':{f'runs/development_mean/{row["id"]}/{o}.npy':a.sha(r.ROOT/f'runs/development_mean/{row["id"]}/{o}.npy') for row in rows for o in r.DEV}})
    best=min([x for x in rows if not x['diagnostic_only']],key=lambda x:x['comparisons']['bestpure']['mean_ratio'])
    print(json.dumps({'rows':10,'selected':[x['id'] for x in chosen],'best_diagnostic':best['id'],'best_comparison':best['comparisons']['bestpure']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','select']);args=p.parse_args();globals()[args.mode]()
