"""Select GPU tiny-event/peak corrections against the frozen V3 strategy."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import HORIZON,NAMES,sha,write
from r70_gpu_study import evaluate
from r70_joint_guards_gpu import directions
from r70_peak_safe_gpu import optimization

DEV=(861,1150)
DAMPING=.75
PROFILES={
 'strict':(np.zeros(5),np.array([.001,.001,.003,.001,.001])),
 'tail':(np.array([-.001,-.002,0.,.0005,.0005]),np.array([.001,.001,.003,.002,.002])),
 'masked':(np.array([0.,0.,0.,-.002,-.002]),np.array([.001,.001,.003,.001,.001])),
 'mean':(np.array([.001,.0005,0.,.001,.001]),np.array([.002,.001,.005,.003,.003])),
}
HEADS=('mape','mae','rmse','mask1','mask2','balanced')

def accepted(score):
    g=score['gains_pct']
    return bool(score['mean_gain_pct']>=.5 and min(g[k] for k in NAMES[:2])>=-.2 and min(g[k] for k in NAMES[3:])>=-.4)

def scored(y,p,base):
    r=evaluate(y,p,base)
    r['legacy_rule_eligible']=r.pop('eligible')
    return r

def build_options(root,origin,base):
    plan=json.loads((root/'plan.json').read_text())
    pool={}; audit={}; raw={}
    for variant in plan['variants']:
        for seed in plan['seeds']:
            for step in plan['checkpoints']:
                name=f'{variant}_{seed}_{step}'
                folder=root/str(origin)
                meta=json.loads((folder/(name+'.json')).read_text())
                assert meta['max_label']<origin and meta['future_feature_mutation_equal']
                assert meta['parameter_delta_l2']>0 and 'RTX 5090' in meta['gpu']
                assert sha(folder/(name+'.pt'))==meta['checkpoint_sha256']
                assert sha(folder/(name+'.npz'))==meta['predictions_sha256']
                with np.load(folder/(name+'.npz'),allow_pickle=False) as z:
                    pred=z['predictions'].astype(float); prob=z['probabilities'].astype(float)
                assert pred.shape==(289,273,6) and prob.shape==(289,273,9)
                assert np.isfinite(pred).all() and (pred>=1).all()
                np.testing.assert_allclose(prob.sum(-1),1.,rtol=1e-6,atol=1e-6)
                raw[name]=(pred,prob); audit[name]=meta
    for step in plan['checkpoints']:
        for variant in plan['variants']:
            items=[raw[f'{variant}_{s}_{step}'] for s in plan['seeds']]
            raw[f'ensemble_{variant}_{step}']=(np.mean([v[0] for v in items],0),np.mean([v[1] for v in items],0))
    for name,(pred,prob) in raw.items():
        for index,head in enumerate(HEADS):
            change=pred[...,index]-base
            if head=='mape':
                limit=np.where(base>=1e6,.40,.98)*base
                change=np.clip(change,-limit,0.)
            elif head in ('mae','rmse'):
                change=np.clip(change,-.30*base,.30*base)*np.clip((base-1e5)/4e5,0.,1.)
            elif head in ('mask1','mask2'):
                change=np.clip(change,-.50*base,.50*base)*np.clip((base-1000.)/9000.,0.,1.)
            else:
                change=np.clip(change,-.30*base,.30*base)
            pool[name+'_'+head]=np.maximum(base+change,1.)
        tiny=prob[...,1]+prob[...,2]
        target=np.minimum(pred[...,0],5.)
        limit=np.where(base>=1e6,.40,.98)*base
        for cutoff in (.002,.01,.05):
            gate=tiny/(tiny+cutoff)
            pool[name+'_hazard_'+str(cutoff)]=np.maximum(base+gate*np.clip(target-base,-limit,0.),1.)
    return pool,audit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','reference','training','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--stage',choices=('develop','retrospective','formal'),required=True)
    args=p.parse_args()
    truth=pd.read_csv(args.data/'grid_train.csv').iloc[:,1:].to_numpy(float)
    manifest=json.loads((args.reference/'manifest.json').read_text())
    def base(o):
        path=args.reference/f'prediction_{o}.npy'
        assert sha(path)==manifest['predictions'][str(o)]['prediction_sha256']
        return np.load(path,allow_pickle=False)
    if args.stage=='develop':
        args.output.mkdir(parents=True)
        write(args.output/'plan.json',dict(reference='V3',development=DEV,retrospective=1439,
            retrospective_previously_explored=True,damping=DAMPING,
            source_sha256=sha(Path(__file__)),training_plan_sha256=sha(args.training/'plan.json'),
            profiles={k:(a.tolist(),b.tolist()) for k,(a,b) in PROFILES.items()}))
        bases={o:base(o) for o in DEV}; banks={}; audits={}
        for o in DEV:
            banks[o],audits[o]=build_options(args.training,o,bases[o])
        y=np.concatenate([truth[o:o+HORIZON] for o in DEV]); b=np.concatenate(list(bases.values()))
        single=[]
        for name in banks[DEV[0]]:
            pred=np.concatenate([banks[o][name] for o in DEV])
            per=[scored(truth[o:o+HORIZON],banks[o][name],bases[o]) for o in DEV]
            single.append(dict(name=name,score=scored(y,pred,b),per_window=per))
        keep=set()
        for family in ('shared','embedded','ensemble'):
            rows=[r for r in single if r['name'].startswith(family+'_')]
            for metric in NAMES:
                keep.add(max(rows,key=lambda r:r['score']['gains_pct'][metric])['name'])
                keep.add(max(rows,key=lambda r:min(q['gains_pct'][metric] for q in r['per_window']))['name'])
        names=tuple(n for n in banks[DEV[0]] if n in keep)
        matrices={o:directions(bases[o],bases[o],{n:banks[o][n] for n in names}) for o in DEV}
        data=[(truth[o:o+HORIZON].ravel(),bases[o].ravel(),matrices[o]) for o in DEV]
        rows=[]
        for profile,(pooled,window) in PROFILES.items():
            w,solver=optimization(data,pooled,window)
            pred={o:np.maximum(bases[o].ravel()+DAMPING*matrices[o]@w,1.) for o in DEV}
            score=scored(y.ravel(),np.concatenate(list(pred.values())),b.ravel())
            per=[scored(truth[o:o+HORIZON].ravel(),pred[o],bases[o].ravel()) for o in DEV]
            rows.append(dict(profile=profile,weights=w.tolist(),score=score,per_window=per,
                eligible=bool(accepted(score) and solver['minimum_constraint']>=-1e-8 and all(r['mean_gain_pct']>0 for r in per)),
                worst_window=min(r['mean_gain_pct'] for r in per),solver=solver))
        selected=max((r for r in rows if r['eligible']),key=lambda r:r['worst_window'],default=None)
        write(args.output/'frozen_selection.json',dict(selected=selected,profiles=rows,single=single,
              options=names,training_audit=audits,damping=DAMPING))
        print(json.dumps(dict(selected=selected,screened=len(single),kept=len(names)),default=float),flush=True)
        return
    frozen=json.loads((args.output/'frozen_selection.json').read_text())
    assert frozen['selected'] is not None
    o=1439 if args.stage=='retrospective' else 1728
    b=base(o); pool,audit=build_options(args.training,o,b)
    pred=np.maximum(b+(frozen['damping']*directions(b,b,{n:pool[n] for n in frozen['options']})@np.array(frozen['selected']['weights'])).reshape(b.shape),1.)
    np.save(args.output/f'prediction_{o}.npy',pred)
    if o==1439:
        score=scored(truth[o:o+HORIZON],pred,b)
        write(args.output/'retrospective.json',dict(eligible=accepted(score),score=score,training_audit=audit))
        print(json.dumps(dict(accepted=accepted(score),score=score),default=float),flush=True)
    else:
        assert json.loads((args.output/'retrospective.json').read_text())['eligible']
        t=pd.read_csv(args.data/'grid_test.csv'); t[t.columns[1:]]=pred
        csv=args.output/'grid273_TINY_PEAK_V4.csv'; t.to_csv(csv,index=False,float_format='%.10f')
        check=pd.read_csv(csv)
        assert check.shape==(289,274) and check.columns.equals(t.columns) and check.timestamp.equals(t.timestamp)
        np.testing.assert_allclose(check.iloc[:,1:],pred,rtol=1e-14,atol=1e-8)
        write(args.output/'export.json',dict(candidate_sha256=sha(csv),training_audit=audit))

if __name__=='__main__':
    main()
