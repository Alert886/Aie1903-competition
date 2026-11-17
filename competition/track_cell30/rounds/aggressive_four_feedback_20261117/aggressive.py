"""Small predeclared affine stacking study with explicit temporal cutoffs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,importlib.util
import numpy as np
from scipy.optimize import minimize

P=Path(__file__).resolve().parent;PREV=P.parent/'official_four_model_reweight_20261117'
spec=importlib.util.spec_from_file_location('previous',PREV/'reweight.py')
lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib)
NAMES=lib.NAMES;ORIGINS=[861,1150,1439,1728]

def fit(y,bs,ds,official,config):
    risks=[lib.Risk(y[o-290:o-290+289],bs[o],ds[o]) for o in [861,1150]]
    pool=lib.Risk(np.concatenate([y[o-290:o-290+289] for o in [861,1150]]),np.concatenate([bs[o] for o in [861,1150]]),np.concatenate([ds[o] for o in [861,1150]]))
    b=np.concatenate([bs[o] for o in [861,1150]]).ravel()
    d=np.concatenate([ds[o] for o in [861,1150]]).reshape(-1,4)
    scale=np.maximum(b,100000.)
    def objective(x):
        w=x[:4];g,j=pool.evaluate(w);m,dm=official(w)
        value=-x[4]-.2*g.mean()+config['ridge']*(w@w)+config['official_mse_weight']*(m-1)
        grad=-.2*j.mean(0)+2*config['ridge']*w+config['official_mse_weight']*dm
        return value,np.r_[grad,-1.]
    def con(x):
        w=x[:4];g,j=pool.evaluate(w)
        vals=[g-x[4],np.array([config['sum_max']-w.sum(),w.sum()+.5,1.2-abs(w).sum()])]
        jac=[np.column_stack([j,-np.ones(5)]),np.column_stack([np.array([-np.ones(4),np.ones(4),-np.sign(w)]),np.zeros(3)])]
        for risk in risks:
            gg,jj=risk.evaluate(w);vals.append(gg+.005);jac.append(np.column_stack([jj,np.zeros(5)]))
        shift=(d@w)/scale;dd=d/scale[:,None]
        vals.extend([.35-shift,.35+shift,(b+d@w)/scale])
        jac.extend([np.column_stack([-dd,np.zeros(len(b))]),np.column_stack([dd,np.zeros(len(b))]),np.column_stack([dd,np.zeros(len(b))])])
        return np.concatenate(vals),np.vstack(jac)
    r=minimize(objective,np.zeros(5),method='SLSQP',jac=True,bounds=[tuple(config['bounds'])]*4+[(-.02,.1)],
               constraints=[{'type':'ineq','fun':lambda x:con(x)[0],'jac':lambda x:con(x)[1]}],options={'maxiter':220,'ftol':2e-10})
    w=r.x[:4];g,_=pool.evaluate(w);window=[risk.evaluate(w)[0] for risk in risks]
    return w,{'config':config,'success':bool(r.success),'message':r.message,'min_constraint':float(con(r.x)[0].min()),
              'weights':dict(zip(['Substantial',*NAMES],[float(1-w.sum()),*w.tolist()])),
              'fit_pooled_gain_pct':(100*g).tolist(),'fit_window_gain_pct':(100*np.array(window)).tolist(),
              'selection_value':float(g.min()-.1*np.maximum(-np.array(window),0).mean()),
              'formal_identity_rmse':float(np.sqrt(official(w)[0])*857423.2306)}

def main():
    y,bs,ds,expert=lib.data();official,geometry=lib.official_geometry(bs,expert)
    plan=json.loads((P/'PLAN.json').read_text());weights={};fits={}
    for config in plan['predeclared_arms']:
        w,info=fit(y,bs,ds,official,config);weights[config['id']]=w;fits[config['id']]=info
        print(config['id'],json.dumps(info),flush=True)
    eligible=[n for n,r in fits.items() if r['success'] and r['min_constraint']>=-1e-6 and min(r['fit_pooled_gain_pct'])>1e-5 and r['formal_identity_rmse']<857423.2306]
    selected=max(eligible,key=lambda n:fits[n]['selection_value']) if eligible else None
    frozen={'selected_from_fit':selected,'fits':fits,'fit_origins':[861,1150],'historical_max_target_used_in_fit':1438,
            'frozen_before_current_1439_evaluation':True,'official_aggregate_feedback_used':True}
    (P/'frozen_weights.json').write_text(json.dumps(frozen,indent=2),encoding='utf8')
    # Only now evaluate the final historical window. No refit from this diagnostic.
    predictions={};evaluations={}
    yy=np.concatenate([y[o-290:o-290+289] for o in [861,1150,1439]])
    bpool=np.concatenate([bs[o] for o in [861,1150,1439]])
    for n,w in weights.items():
        rows={};passed=True
        for o in ORIGINS:
            pred=bs[o]+ds[o]@w;predictions[f'{n}_{o}']=pred
            bounds=np.max(abs(pred-bs[o])/np.maximum(bs[o],100000))
            valid=bool(np.isfinite(pred).all() and (pred>=0).all() and bounds<=.35+1e-7);passed&=valid
            row={'valid_forecast':valid,'maximum_relative_correction_with_100k_floor':float(bounds)}
            if o!=1728:
                yt=y[o-290:o-290+289];m=lib.score(yt,pred)
                row.update({'metrics':m.tolist(),'gain_parent_pct':(100*(1-m/lib.score(yt,bs[o]))).tolist()})
            rows[str(o)]=row
        pooled=lib.score(yy,np.concatenate([predictions[f'{n}_{o}'] for o in [861,1150,1439]]))
        rows['pooled']={'metrics':pooled.tolist(),'gain_parent_pct':(100*(1-pooled/lib.score(yy,bpool))).tolist()}
        rows['valid_all_origins']=passed;evaluations[n]=rows
    deploy=selected if selected and evaluations[selected]['valid_all_origins'] else None
    report={'selected':deploy,'frozen_selection':selected,'fits':fits,'evaluations':evaluations,
            'official_geometry':geometry,'metric_order':['MAE','RMSE','MAPE','masked_low','masked_high'],
            'baseline':'Matched Substantial in every origin, not Second/Clean7',
            'history_not_independent_blind':True,'official_affine_mae_mape_unknown':True}
    np.savez_compressed(P/'predictions.npz',**predictions)
    (P/'results.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('SELECTED',deploy,flush=True)
    for n in evaluations:print(n,'pooled',evaluations[n]['pooled'],'1439',evaluations[n]['1439'],'valid',evaluations[n]['valid_all_origins'],flush=True)

if __name__=='__main__':main()
