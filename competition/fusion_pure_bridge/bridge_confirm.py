"""Authorized, one-shot frozen bridge confirmation. No training or refitting."""
from pathlib import Path
import argparse, time
import numpy as np
import pandas as pd
import bridge_dev as dev
known=dev.known;b=dev.b;ROOT=dev.ROOT;PURE=ROOT.parent/'lstm_pure_refine'


def candidates():return {c['name']:c for c in b.read(ROOT/'dev_binding.json')['candidates']}


def pure_path(candidate,origin,seed):
    return PURE/f'runs/models/{candidate["frozen_identity"]["config"]["name"]}/seed{seed}/{origin}/prediction0150.npy'


def bind_authorized():
    target=ROOT/'confirmation_inputs.json';assert not target.exists()
    frozen=b.read(ROOT/'runs/frozen.json');assert frozen['source_sha256']==b.sha(ROOT/'bridge_dev.py')
    authorization=b.read(ROOT/'confirmation_authorization.json');assert authorization['frozen_sha256']==b.sha(ROOT/'runs/frozen.json')
    result={'created_unix':time.time(),'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'source_sha256':b.sha(__file__),'models':{},'missing':[]}
    for candidate in candidates().values():
        assert b.sha(PURE/'runs/frozen.json')==candidate['frozen_identity']['frozen_sha256']
        result['models'][candidate['name']]={}
        for seed in [42,1903,2026]:
            result['models'][candidate['name']][str(seed)]={}
            for origin in b.ALL+[1728]:
                path=pure_path(candidate,origin,seed)
                if not path.exists():result['missing'].append({'name':candidate['name'],'seed':seed,'origin':origin});continue
                complete=b.read(path.parent/'complete.json')['identity']
                assert complete['source']==candidate['frozen_identity']['source'] and complete['origin']==origin
                assert complete['config']['seed']==seed and complete['config']['name']==candidate['frozen_identity']['config']['name']
                assert complete['data']==known.b.Data().fingerprint
                result['models'][candidate['name']][str(seed)][str(origin)]={'path':str(path),'sha256':b.sha(path),'complete_sha256':b.sha(path.parent/'complete.json')}
    b.write(target,result)


def apply(recipe,base,pure):
    load=b.hats(base);gate=load if recipe['groups']==5 else np.eye(3)[np.digitize(base,[3e5,1e6])]
    delta=np.expm1(np.log1p(base)+np.clip(np.log1p(pure)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
    d=np.stack([delta*gate[...,k] for k in range(recipe['groups'])]+[base*load[...,k] for k in range(5)],-1)
    return np.maximum(base+d@np.array(recipe['coefficients']),0)


def predict(recipe,origin,seed=42):
    manifest=b.read(ROOT/'confirmation_inputs.json');assert manifest['frozen_sha256']==b.sha(ROOT/'runs/frozen.json')
    source=manifest['models'][recipe['pure_candidate']][str(seed)][str(origin)]
    path=pure_path(candidates()[recipe['pure_candidate']],origin,seed)
    assert b.sha(path)==source['sha256'];pure=np.load(path,allow_pickle=False)
    assert pure.shape==(289,217) and np.isfinite(pure).all() and (pure>=0).all()
    return apply(recipe,known.load(origin)['current'],pure)


def mean_comparison(ps):
    frozen=b.read(ROOT.parent/'fusion_mean_next/runs/frozen.json');data=b.Data();result={}
    for row in frozen['selected']:
        scores=[]
        for origin in b.ALL:
            category='development' if origin in b.DEV else 'confirmation'
            reference=np.load(ROOT.parent/f'fusion_mean_next/runs/{category}/{row["name"]}/{origin}.npy')
            y=data.values[origin:origin+289];m=b.metrics(y,ps[origin]);r=b.metrics(y,reference)
            scores.append([m[k]/r[k] for k in b.METRICS])
        ratios=np.array(scores)
        result[row['name']]={'mean_gain_percent':float(100*(1-ratios.mean())),
            'metric_gain_percent':dict(zip(b.METRICS,(100*(1-ratios.mean(0))).tolist())),
            'improved_mean_metrics':int((ratios.mean(0)<1).sum()),'improved_origins':int((ratios.mean(1)<1).sum()),
            'worst_metric_ratio':float(ratios.max())}
    return result


def confirm():
    out=ROOT/'runs/confirmation.json';assert not out.exists();frozen=b.read(ROOT/'runs/frozen.json')
    assert frozen['source_sha256']==b.sha(ROOT/'bridge_dev.py') and frozen['protocol_sha256']==b.sha(ROOT/'protocol.json')
    rows=[];manifest=b.read(ROOT/'confirmation_inputs.json')
    for recipe in frozen['selected']:
        ps={origin:predict(recipe,origin) for origin in b.CONFIRM};folder=ROOT/f'runs/confirmation/{recipe["name"]}';folder.mkdir(parents=True,exist_ok=True)
        for origin,p in ps.items():np.save(folder/f'{origin}.npy',p)
        row={'name':recipe['name'],'confirmation':known.report(ps,b.CONFIRM)}
        for origin in b.DEV:
            p=predict(recipe,origin);expected=np.load(ROOT/f'runs/development/{recipe["name"]}/{origin}.npy');assert np.array_equal(p,expected);ps[origin]=p
        row['all_six']=known.report(ps,b.ALL);row['versus_mean_options']=mean_comparison(ps)
        if '1728' in manifest['models'][recipe['pure_candidate']]['42']:
            p=predict(recipe,1728);folder=ROOT/'runs/final_predictions';folder.mkdir(parents=True,exist_ok=True);np.save(folder/f'{recipe["name"]}.npy',p)
            data=b.Data();f=pd.DataFrame(p,columns=data.columns);f.insert(0,'timestamp',data.timestamps[1728:]);f.to_csv(folder/f'{recipe["name"]}.csv',index=False)
            row['final_prediction']=True
        else:row['final_prediction']=False
        rows.append(row);print('CONFIRM',recipe['name'],row['all_six']['current'],row['all_six']['strong'],flush=True)
    b.write(out,{'results':rows,'created_unix':time.time(),'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'input_manifest_sha256':b.sha(ROOT/'confirmation_inputs.json'),
        'source_sha256':b.sha(__file__),'no_refitting':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['bind','confirm']);args=parser.parse_args()
    (bind_authorized if args.command=='bind' else confirm)()
