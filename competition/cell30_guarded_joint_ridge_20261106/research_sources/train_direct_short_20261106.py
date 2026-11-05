"""Nested prefix-only direct 1..24-step cellular forecasting specialists."""
import os
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
import sys,json,time,traceback
import numpy as np
import pandas as pd
import lightgbm as lgb
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import OLD,PREV,score,write,sha,ORIGINS,PRIMARY,H
from round33_protocol import metrics,METRICS
OUT=BASE/'work/cell30_direct_short_20261106_v1'
LEADS=[1,3,6,12,24]
LOSSES=['joint','mae','mse']
PARAMS=dict(num_leaves=15,max_depth=4,learning_rate=.04,min_data_in_leaf=128,lambda_l2=30.,
            verbosity=-1,seed=1903,deterministic=True,force_col_wise=True,num_threads=4,feature_pre_filter=False)

def make_features(y,t,h):
    t=np.asarray(t,dtype=int).ravel();h=np.broadcast_to(np.asarray(h,dtype=int),t.shape)
    assert t.min()>=48 and (h>=1).all() and (h<=24).all()
    last=y[t];fields=[np.broadcast_to(np.arange(30)[None,:],last.shape),np.log1p(last)]
    for lag in [1,2,3,6,12,24,48]:fields.append(np.log1p(y[t-lag]))
    for length in [6,12,48]:
        vals=np.stack([y[t-lag] for lag in range(length)])
        fields+=[np.log1p(vals.mean(0)),np.log1p(vals.std(0))]
    season_idx=t+h-288
    seasonal=np.where(season_idx[:,None]>=0,y[np.maximum(season_idx,0)],last)
    fields+=[np.log1p(seasonal),np.clip(np.log((seasonal+1)/(last+1)),-3,3)]
    phase=(t+h-2)*2*np.pi/288
    broadcast=lambda a:np.broadcast_to(a[:,None],last.shape)
    fields+=[broadcast(np.sin(phase)),broadcast(np.cos(phase)),broadcast(np.log1p(h)),
       broadcast(np.log1p(last.mean(1))),broadcast(np.log1p(np.stack([y[t-lag] for lag in range(6)]).mean((0,2)))),
       broadcast((season_idx>=0).astype(float))]
    x=np.stack(fields,-1)
    assert np.isfinite(x).all()
    return x

def training_data(y,end):
    ts=[];hs=[]
    for h in LEADS:
        ticks=np.arange(48,end-h,3);ts.append(ticks);hs.append(np.full(len(ticks),h))
    t=np.concatenate(ts);h=np.concatenate(hs);assert (t+h<end).all()
    x=make_features(y,t,h);b=y[t];truth=y[t+h]
    weight=np.broadcast_to(np.exp(-(end-1-(t+h))/576)[:,None],b.shape).copy()
    return x,truth,b,weight,int((t+h).max())

def train(x,y,b,w,kind,rounds):
    yy=y.ravel()/1e6;bb=b.ravel()/1e6;target=yy-bb;w=w.ravel();w=w/w.mean()
    if kind=='joint':
        normal=metrics(y,b);n=len(yy);scale=np.full(n,1/max(normal[0]/1e6,1e-6))
        for threshold,index in [(0,2),(.3,3),(1.,4)]:
            mask=yy>0 if threshold==0 else yy>=threshold
            scale[mask]+=n/(mask.sum()*yy[mask]*max(normal[index]/100,1e-6))
        rmse=max(normal[1]/1e6,1e-6);eps=max(normal[0]/1e6*.02,1e-5)
        def objective(pred,data):
            e=pred-target;root=np.sqrt(e*e+eps*eps)
            return w*(scale*e/root+e/rmse**2)/5,w*(scale*eps**2/root**3+1/rmse**2)/5
        objective_name=objective
    else:objective_name='regression_l1' if kind=='mae' else 'regression'
    ds=lgb.Dataset(x.reshape(-1,x.shape[-1]),label=target,weight=w if kind!='joint' else None,categorical_feature=[0],free_raw_data=False)
    return lgb.train(dict(PARAMS,objective=objective_name),ds,num_boost_round=rounds)

def forecast(model,y,origin,rounds=None):
    x=make_features(y,np.full(24,origin-1),np.arange(1,25))
    pred=model.predict(x.reshape(-1,x.shape[-1]),num_iteration=rounds).reshape(24,30)*1e6+y[origin-1]
    return np.maximum(pred,1),x

def main():
    assert not (OUT/'plan.json').exists()
    write(OUT/'plan.json',dict(source_sha256=sha(__file__),origins=ORIGINS,primary=PRIMARY,leads=LEADS,params=PARAMS,losses=LOSSES,
      train='Direct residual relative to last observed flow, pooled recurring cells, features from observation index t or earlier; target at t+h before training cutoff; every3 anchors',
      inner_validation='Last72 prefix rows, three disjoint 24-step forecasts; train labels strictly before prefix_end-72; choose 40/80/160 trees by mean ratio of five metrics versus persistence; refit full prefix',
      cold='If prefix end<432, fixed80 rounds; no backward or future fill',
      outer='Original three disjoint 289-step forecast windows; new short expert used only leads1..24 then original parent',
      integration='Parents previous LoRA or learned full_mae04; exponential tau3/6/12; global or predicted-flow clip((parent-300k)/700k)',
      history_previously_explored=True,independent_hidden_test=False,automatic_submission=False))
    y=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchor={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS}
    parents=dict(anchor=anchor,learned={o:np.load(PREV/f'predictions/{o}/full_mae04.npy') for o in ORIGINS})
    specs={f'{kind}_{parent}_{gate}_tau{tau}':dict(kind=kind,parent=parent,gate=gate,tau=tau)
           for kind in LOSSES for parent in parents for gate in ['global','protect300k'] for tau in [3,6,12]}
    predictions={name:{} for name in specs};experts={};audit=[];start=time.monotonic()
    for o in ORIGINS:
        full=training_data(y,o)
        cutoff=o-72;inner=training_data(y,cutoff) if o>=432 else None
        for kind in LOSSES:
            rounds=80;validation=[]
            if inner:
                inner_model=train(*inner[:4],kind,160)
                origins=[cutoff,cutoff+24,cutoff+48]
                truth=np.concatenate([y[s:s+24] for s in origins]);control=np.concatenate([np.broadcast_to(y[s-1],(24,30)) for s in origins]);bs=metrics(truth,control)
                for trees in [40,80,160]:
                    p=np.concatenate([forecast(inner_model,y,s,trees)[0] for s in origins]);ratios=metrics(truth,p)/bs
                    validation.append(dict(rounds=trees,ratios=ratios.tolist(),mean_ratio=float(ratios.mean())))
                rounds=min(validation,key=lambda r:(r['mean_ratio'],r['rounds']))['rounds']
            model=train(*full[:4],kind,rounds);pred,x=forecast(model,y,o)
            changed=y.copy();changed[o:]=1e12
            np.testing.assert_array_equal(x,make_features(changed,np.full(24,o-1),np.arange(1,25)))
            path=OUT/f'models/{o}/{kind}.txt';path.parent.mkdir(parents=True,exist_ok=True);model.save_model(str(path))
            reload=lgb.Booster(model_file=str(path));np.testing.assert_array_equal(pred,forecast(reload,y,o)[0])
            target=OUT/f'experts/{o}/{kind}.npy';target.parent.mkdir(parents=True,exist_ok=True);np.save(target,pred)
            np.save(target.with_name(kind+'_features.npy'),x)
            experts[o,kind]=pred
            record=dict(origin=o,kind=kind,rounds=rounds,max_training_label=full[4],inner_cutoff=cutoff if inner else None,
                inner_validation=validation,future_feature_mutation_equal=True,reload_max_difference=0,model_sha256=sha(path))
            audit.append(record);write(OUT/'audit.json',audit)
            print('DIRECT_FIT',o,kind,rounds,flush=True)
        for name,v in specs.items():
            parent=parents[v['parent']][o];p=parent.copy();gate=1 if v['gate']=='global' else np.clip((parent[:24]-3e5)/7e5,0,1)
            w=np.exp(-(np.arange(24)+1)/v['tau'])[:,None]*gate
            p[:24]=np.maximum(parent[:24]+w*(experts[o,v['kind']]-parent[:24]),1)
            predictions[name][o]=p
            target=OUT/f'predictions/{o}/{name}.npy';target.parent.mkdir(parents=True,exist_ok=True);np.save(target,p)
        write(OUT/'progress.json',dict(status='running',origin=o,seconds=time.monotonic()-start))
    rows=[dict(model=name,**score(y,p,anchor)) for name,p in predictions.items()]
    passed=[r['model'] for r in rows if r['comprehensive_gate_passed']]
    for name,p in predictions.items():
        table=template.copy();table.iloc[:,1:]=p[1728]
        target=OUT/f'submissions/CELL30_DIRECT_{name}.csv';target.parent.mkdir(parents=True,exist_ok=True);table.to_csv(target,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,gate_passed=passed,audit=audit,specs=specs,seconds=time.monotonic()-start,
        history_previously_explored=True,independent_hidden_test=False,automatic_submission=False)
    write(OUT/'evaluation.json',result);write(OUT/'progress.json',dict(status='complete',seconds=result['seconds']))
    print('RESULT',json.dumps(dict(gate_passed=passed,rows=[dict(model=r['model'],gains=r['gains_pct'],wins=r['dual_absolute_winning_windows']) for r in rows]),ensure_ascii=False),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:write(OUT/'failure.json',dict(error=traceback.format_exc()));raise
