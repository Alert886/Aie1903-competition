"""Short-horizon continuity experts with predeclared exponential crossfades."""
import os
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
BASE=Path('/ai/aie1903')
OLD=BASE/'work/r83_reconstruction_v1/competition'
PREV=BASE/'work/cell30_learned_fusion_v1'
EXT=BASE/'work/cell30_external_fusion_replay_v1/experiment_v1'
OUT=BASE/'work/cell30_horizon_bridge_20261106_v2'
sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import score,write,sha,ORIGINS,PRIMARY,H
from round33_protocol import metrics,METRICS
SPECS={f'{expert}_tau{tau}':dict(expert=expert,tau=tau) for expert in ['persistence','ridge','var'] for tau in [3,6,12]}

def var_predict(y,o):
    past=np.array(y[:o],dtype=float,order='C',copy=True)
    z=np.log1p(past);mu=z.mean(0);scale=np.maximum(z.std(0),.1);a=(z-mu)/scale
    xs=np.concatenate([a[2:-1],a[1:-2],a[:-3]],axis=1);target=a[3:]-a[2:-1]
    fit=Ridge(alpha=100.,solver='cholesky').fit(xs,target)
    values=[*a.copy()];pred=[]
    for _ in range(H):
        x=np.r_[values[-1],values[-2],values[-3]][None,:]
        delta=np.clip(fit.predict(x)[0],-.5,.5)
        next_value=values[-1]+delta
        next_value=np.clip(next_value,a.min(0)-.5,a.max(0)+.5)
        values.append(next_value);pred.append(np.maximum(np.expm1(next_value*scale+mu),1))
    return np.array(pred),dict(mean=mu.tolist(),scale=scale.tolist(),coef=fit.coef_.tolist(),intercept=fit.intercept_.tolist(),alpha=100.)

def main():
    assert not (OUT/'plan.json').exists()
    write(OUT/'plan.json',dict(specs=SPECS,source_sha256=sha(__file__),primary=PRIMARY,
        formula='anchor+exp(-h/tau)*(short_expert-anchor); tau in 5-minute steps; first forecast uses h=1',
        training='Ridge from original package prefix-only recursion; VAR fits all prefix one-step log-standardized return labels, alpha100, lags1/2/3; persistence last observed value',
        selectors='Completed disjoint primary forecasts only; require all five past pooled metrics improve; fixed baseline if none',
        no_current_future_truth=True,history_previously_explored=True,official_score_available=False,automatic_submission=False))
    frame=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv');y=frame.iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchor={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS}
    pred={name:{} for name in SPECS};experts={};audit=[]
    for o in ORIGINS:
        var,model=var_predict(y,o)
        changed=y.copy();changed[o:]=1e12
        np.testing.assert_array_equal(var,var_predict(changed,o)[0])
        write(OUT/f'models/{o}/var.json',dict(origin=o,max_training_label=o-1,**model))
        experts[o]=dict(persistence=np.broadcast_to(y[o-1],(H,30)).copy(),ridge=np.load(EXT/f'expert_predictions/{o}/ridge.npy'),var=var)
        for name,expert in experts[o].items():
            target=OUT/f'experts/{o}/{name}.npy';target.parent.mkdir(parents=True,exist_ok=True);np.save(target,expert)
        for name,spec in SPECS.items():
            w=np.exp(-(1+np.arange(H))/spec['tau'])[:,None]
            p=np.maximum(anchor[o]+w*(experts[o][spec['expert']]-anchor[o]),1)
            pred[name][o]=p
            target=OUT/f'predictions/{o}/{name}.npy';target.parent.mkdir(parents=True,exist_ok=True);np.save(target,p)
        audit.append(dict(origin=o,max_training_label=o-1,future_mutation_equal=True))
    selected={};selection=[]
    for o in ORIGINS:
        prior=[s for s in PRIMARY if s+H<=o];eligible=[]
        if prior:
            truth=np.concatenate([y[s:s+H] for s in prior]);bs=metrics(truth,np.concatenate([anchor[s] for s in prior]))
            for name in SPECS:
                ratios=metrics(truth,np.concatenate([pred[name][s] for s in prior]))/bs
                if (ratios<1).all():eligible.append((float(ratios.mean()),name))
        chosen=min(eligible)[1] if eligible else 'anchor';selected[o]=pred[chosen][o] if chosen!='anchor' else anchor[o]
        selection.append(dict(origin=o,chosen=chosen,completed_primary=prior))
    rows=[dict(model=name,**score(y,p,anchor)) for name,p in pred.items()]
    selector=dict(model='causal_selected',**score(y,selected,anchor))
    for name,p in {**pred,'causal_selected':selected}.items():
        table=template.copy();table.iloc[:,1:]=p[1728]
        path=OUT/f'submissions/CELL30_BRIDGE_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,selector=selector,selection=selection,audit=audit,
                gate_passed=[r['model'] for r in rows+[selector] if r['comprehensive_gate_passed']],
                history_previously_explored=True,independent_hidden_test=False,automatic_submission=False)
    write(OUT/'evaluation.json',result)
    print(json.dumps(dict(gate_passed=result['gate_passed'],summary=[dict(model=r['model'],gains=r['gains_pct'],wins=r['dual_absolute_winning_windows']) for r in rows+[selector]]),ensure_ascii=False))
if __name__=='__main__':main()
