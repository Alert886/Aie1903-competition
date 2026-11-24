"""A stronger independent peak shape, retaining the same middle correction."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from asymmetric import P,OLD,OS,H,EVAL,score,masses,middle,summarize
ROOT=P.parents[2];R65=ROOT/'round65_cell30_seven_family_grand_pareto_20261104'
ARMS=['r65_native_gate','r65_expert_gate']


def load_expert():
    cache=P/'r65_pure_inputs.npz'
    if cache.exists():
        with np.load(cache) as saved:
            out={o:saved[str(o)].copy() for o in OS}
        assert all(v.shape==(H,30) and np.isfinite(v).all() for v in out.values())
        return out
    out={o:np.load(R65/f'predictions/{o}/causal_selected.npy') for o in OS if o!=1728}
    f=pd.read_csv(R65/'submissions/cell30_R65_SEVEN_FAMILY_GRAND_PARETO_PURE_CAUSAL.csv')
    expected=pd.read_csv(ROOT/'track_cell30/rounds/rank1_rel3_guarded_20261114/refs/pct_specialist/cell_30_test.csv')
    assert list(f.columns)==list(expected.columns) and f.iloc[:,0].equals(expected.iloc[:,0])
    out[1728]=f.iloc[:,1:].to_numpy(float)
    meta=json.loads((R65/'frozen.json').read_text())
    for r in meta['records']:
        o=r['origin'];assert r['last_observed_index']==o-1
        assert all(s+H<=o for s in r['selection'].get('origins',[]))
    return out


def main():
    plan={'arms':ARMS,'middle_anchor':'unchanged','correction':'.25*gate^2*clip(R65pure-parent,-.2*parent,.2*parent)',
          'gates':{'r65_native_gate':'native calibrated P(Y>=3m)','r65_expert_gate':'expit(log(R65pure/3m)/.35)'},
          'reason':'Native-mean upward boosts reduce some MSE damage but cost the other losses; use a separately trained peak shape allowing both upward and downward changes.',
          'provenance':'Historical R65 causal_selected; formal PURE_CAUSAL CSV, no formal-only weekend override. Official RMSE leader is WEEKEND_ADAPTED, so its score is not assigned to this pure component.',
          'limitations':'R65 frozen recipe inherits legacy selection/Sunday exposure, as does the parent. New gate has no target input, no per-Cell override, no weight sweep.'}
    (P/'expert_peak_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));r65=load_expert();preds={}
    np.savez_compressed(P/'r65_pure_inputs.npz',**{str(o):v for o,v in r65.items()})
    for o in OS:
        b=bank[f'latest_{o}'];q=bank[f'quantiles_{o}'];m,_=masses(o,bank,y[:o-290],'group');anchor=middle(o,bank,y[:o-290])
        gates={'r65_native_gate':(m*(q>=3e6)).sum(0),'r65_expert_gate':expit(np.log(np.maximum(r65[o],1)/3e6)/.35)}
        for arm,g in gates.items():preds[f'{arm}_{o}']=anchor+.25*g**2*np.clip(r65[o]-b,-.2*b,.2*b)
    result={'plan':plan,'candidates':summarize(preds,bank,y,ARMS)}
    np.savez_compressed(P/'expert_peak_predictions.npz',**preds);(P/'expert_peak_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
