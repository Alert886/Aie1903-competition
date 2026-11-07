"""Compare grouped/univariate backbone adaptations and bounded direct forecasts.

The 1439 window was previously researched. It is a retrospective check, not
an untouched holdout. Candidate selection below only reads 861 and 1150 labels.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import HORIZON, NAMES, sha, write
from r70_gpu_study import DEV, FINAL, HOLDOUT, evaluate
from r70_joint_guards_gpu import directions
from r70_peak_safe_gpu import optimization
from evaluate_grid_lora import options, action, accepted

DAMPING = .8
FAMILIES = dict(grouped=(80,240), univariate=(160,480))
PROFILES = {
    'protected': (np.array([-.00025,-.00025,0.,-.001,-.001]), np.array([.0003,.0002,.002,.001,.001])),
    'strict': (np.zeros(5), np.array([.0003,.0002,.002,.001,.001])),
    'balanced': (np.array([.0005,.0003,0.,0.,0.]), np.array([.001,.0005,.003,.001,.001])),
    'mean': (np.array([.001,.0005,0.,.001,.001]), np.array([.002,.0015,.005,.003,.003])),
}

def bank(args, origin, base):
    result, audit = {}, {}
    limit = base * (.15+.70/(1.+(base/12000.)**2))
    limit = np.where(base >= 1e6, .02*base, limit)
    for family, steps in FAMILIES.items():
        root = getattr(args, family)
        variants, audit[family] = options(root, origin, base, steps)
        result.update({family+'_innovation_'+k:v for k,v in variants.items()})
        for method in ('raw','log'):
            for step in steps:
                q = np.load(root/str(origin)/method/f'quantiles_{step}.npy',allow_pickle=False)
                for kind in ('median','mean','mape','mask1','mask2'):
                    result[f'{family}_direct_{method}_{step}_{kind}'] = np.maximum(base+np.clip(action(q,kind)-base,-limit,limit),1.)
    return result,audit

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','reference','grouped','univariate','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--stage',choices=('develop','retrospective','formal'),required=True)
    args=parser.parse_args()
    frame=pd.read_csv(args.data/'grid_train.csv')
    truth=frame.iloc[:,1:].to_numpy(float)
    manifest=json.loads((args.reference/'manifest.json').read_text())
    def baseline(o):
        path=args.reference/f'prediction_{o}.npy'
        assert sha(path)==manifest[str(o)]['prediction_sha256']
        return np.load(path,allow_pickle=False)
    if args.stage=='develop':
        args.output.mkdir(parents=True)
        write(args.output/'plan.json',dict(dev=DEV,retrospective=HOLDOUT,retrospective_previously_explored=True,
              damping=DAMPING,families=FAMILIES,profiles={k:(a.tolist(),b.tolist()) for k,(a,b) in PROFILES.items()},
              source_sha256=sha(Path(__file__))))
        bases={o:baseline(o) for o in DEV}
        banks,audits={},{}
        for o in DEV:
            banks[o],audits[o]=bank(args,o,bases[o])
        names=tuple(banks[DEV[0]])
        target=np.concatenate([truth[o:o+HORIZON] for o in DEV])
        reference=np.concatenate([bases[o] for o in DEV])
        single=[]
        for name in names:
            prediction=np.concatenate([banks[o][name] for o in DEV])
            single.append(dict(name=name,score=evaluate(target,prediction,reference)))
        # Only development labels select the best direction for each family,
        # action type, and objective. Keep the constrained search compact.
        keep=set()
        for family in FAMILIES:
            for mode in ('innovation','direct'):
                pool=[row for row in single if row['name'].startswith(family+'_'+mode+'_')]
                for metric in NAMES:
                    keep.add(max(pool,key=lambda row:row['score']['gains_pct'][metric])['name'])
        chosen_names=tuple(n for n in names if n in keep)
        matrices={o:directions(bases[o],bases[o],{n:banks[o][n] for n in chosen_names}) for o in DEV}
        data=[(truth[o:o+HORIZON].ravel(),bases[o].ravel(),matrices[o]) for o in DEV]
        rows=[]
        for name,(pooled,window) in PROFILES.items():
            weights,solver=optimization(data,pooled,window)
            pred={o:np.maximum(bases[o].ravel()+DAMPING*matrices[o]@weights,1.) for o in DEV}
            score=evaluate(target.ravel(),np.concatenate(list(pred.values())),reference.ravel())
            per_window=[evaluate(truth[o:o+HORIZON].ravel(),pred[o],bases[o].ravel()) for o in DEV]
            eligible=bool(accepted(score) and solver['minimum_constraint']>=-1e-8 and all(r['mean_gain_pct']>0 for r in per_window))
            rows.append(dict(profile=name,weights=weights.tolist(),score=score,per_window=per_window,
                             eligible=eligible,worst_window=min(r['mean_gain_pct'] for r in per_window),solver=solver))
        selected=max((r for r in rows if r['eligible']),key=lambda r:r['worst_window'],default=None)
        write(args.output/'frozen_selection.json',dict(selected=selected,dev=rows,single=single,
              options=chosen_names,training_audit=audits,damping=DAMPING))
        print(json.dumps(dict(selected=selected,options=len(chosen_names)),default=float),flush=True)
        return
    freeze=json.loads((args.output/'frozen_selection.json').read_text())
    assert freeze['selected'] is not None
    o=HOLDOUT if args.stage=='retrospective' else FINAL
    p=baseline(o)
    variants,audit=bank(args,o,p)
    variants={n:variants[n] for n in freeze['options']}
    forecast=np.maximum(p+(freeze['damping']*directions(p,p,variants)@np.array(freeze['selected']['weights'])).reshape(p.shape),1.)
    np.save(args.output/f'prediction_{o}.npy',forecast)
    if o==HOLDOUT:
        score=evaluate(truth[o:o+HORIZON],forecast,p)
        write(args.output/'retrospective.json',dict(eligible=accepted(score),score=score,training_audit=audit))
        print(json.dumps(dict(accepted=accepted(score),score=score),default=float),flush=True)
    else:
        assert json.loads((args.output/'retrospective.json').read_text())['eligible']
        template=pd.read_csv(args.data/'grid_test.csv')
        template[template.columns[1:]]=forecast
        csv=args.output/'grid273_CHRONOS_LORA_V3.csv'
        template.to_csv(csv,index=False,float_format='%.10f')
        check=pd.read_csv(csv)
        assert check.shape==(289,274) and check.columns.equals(template.columns) and check.timestamp.equals(template.timestamp)
        np.testing.assert_allclose(check.iloc[:,1:],forecast,rtol=1e-14,atol=1e-8)
        write(args.output/'export.json',dict(csv_sha256=sha(csv),training_audit=audit))

if __name__=='__main__':
    main()
