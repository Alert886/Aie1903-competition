"""Learn incremental risk of the existing downward action from prior outcomes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from asymmetric import P,OLD,OS,H,EVAL,resolved,score,middle,summarize
ARMS=['mse_veto','joint_veto']


def features(o,bank,y,r65):
    b=bank[f'latest_{o}'];q=bank[f'quantiles_{o}'];history=y[:o-290]
    vals=[np.log(np.maximum(b,1)/1e6)]
    for k in [2,6,10,14,18,20]:vals.append(np.log(np.maximum(q[k],1)/np.maximum(b,1)))
    for a in [bank[f'learned_{o}'],r65[o]]:vals.append(np.log(np.maximum(a,1)/np.maximum(b,1)))
    for length in [12,72,288]:
        h=history[-min(length,len(history)):]
        for v in [h.mean(0),np.median(h,axis=0),h.max(0)]:vals.append(np.log(np.maximum(v[None],1)/np.maximum(b,1)))
    vals.append((history[-1][None]/np.maximum(b,1)-1)*np.exp(-np.arange(H)[:,None]/12))
    ix,ch=resolved(o)
    if ix:
        pb=np.stack([bank[f'latest_{s}'][h] for s,h in ch]);target=y[np.array(ix)-290]
        er=(target-pb)/np.maximum(pb,1e5)
        for v in [er.mean(0),np.median(er,axis=0),np.mean(er>0,axis=0)-.5]:vals.append(np.broadcast_to(v[None],b.shape))
    else:vals.extend([np.zeros_like(b)]*3)
    delta=middle(o,bank,y)-b;vals.append(delta/np.maximum(b,1))
    clock=(o+np.arange(H)-2)%288
    for v in [np.sin(2*np.pi*clock/288),np.cos(2*np.pi*clock/288),np.arange(H)/288]:vals.append(np.broadcast_to(v[:,None],b.shape))
    x=np.stack(vals,-1);assert np.isfinite(x).all()
    return x


def risk_targets(y,b,mid):
    up=np.maximum(mid,b);err_mid=abs(mid-y);err_up=abs(up-y);diff=err_mid-err_up
    ref=score(y,b);p3=max(float(np.mean(y>=3e5)),1e-5);p6=max(float(np.mean(y>=1e6)),1e-5)
    return np.stack([diff/ref[0],((mid-y)**2-(up-y)**2)/(2*ref[1]**2),100*diff/y/ref[2],100*diff/y*(y>=3e5)/(p3*ref[3]),100*diff/y*(y>=1e6)/(p6*ref[4])],-1)


def fit_predict(o,bank,y,r65,fb,anchors,save=True):
    ix,ch=resolved(o);ix=np.array(ix)
    B=np.stack([bank[f'latest_{s}'][h] for s,h in ch]);A=np.stack([anchors[s][h] for s,h in ch]);Y=y[ix-290]
    X=np.stack([fb[s][h] for s,h in ch]);negative=A<B-1e-6;targets=risk_targets(Y,B,A)
    assert ix.max()<o
    params={'objective':'regression','num_leaves':4,'max_depth':2,'min_data_in_leaf':300,'learning_rate':.03,'lambda_l2':20,'num_threads':4,'seed':1903,'verbosity':-1,'deterministic':True,'force_col_wise':True}
    xp=fb[o].reshape(-1,X.shape[-1]);pred=[];models=[];training=[]
    for j in range(5):
        ds=lgb.Dataset(X[negative],label=targets[negative,j])
        model=lgb.train(params,ds,num_boost_round=60)
        pred.append(model.predict(xp));training.append(float(np.mean((model.predict(X[negative])-targets[negative,j])**2)));models.append(model)
        if save:
            folder=P/'risk_models';folder.mkdir(exist_ok=True)
            (folder/f'{o}_risk{j}.txt').write_text(model.model_to_string(),encoding='utf8')
    risk=np.stack(pred,-1).reshape(H,30,5)
    b=bank[f'latest_{o}'];a=anchors[o];negative=a<b-1e-6
    masks={'mse_veto':negative&(risk[...,1]>0),'joint_veto':negative&np.all(risk>0,axis=-1)}
    result={name:np.where(mask,b,a) for name,mask in masks.items()}
    info={'max_training_target':int(ix.max()),'unique_resolved_rows':len(ix),'negative_training_points':int((A<B-1e-6).sum()),'params':params,'rounds':60,'training_risk_prediction_mse':training,'veto_fraction':{k:float(v.mean()) for k,v in masks.items()}}
    return result,info,risk


def main():
    plan={'arms':ARMS,'prediction_rule':'Keep original middle action unless a learned risk veto cancels a negative correction; positive corrections are always retained.',
          'learning_task':'Five conditional expected loss differences between retaining and cancelling the negative action, from already resolved forecasts. MSE target divided by2*reference RMSE^2; absolute-risk targets use their reference risks.',
          'veto':{'mse_veto':'predicted MSE difference>0','joint_veto':'all five predicted risk differences>0'},
          'capacity':'5 fixed depth2 four-leaf LightGBM regressors, 60 rounds, minleaf300, L2=20, seed1903',
          'features':'Forecast quantiles, alternative forecasts, causal history levels, past relative-error summaries, correction size, known clock/horizon; no future actuals or fixed troublesome Cell IDs',
          'validation':'Same three historical windows; no depth/threshold/round tuning. Training risk accuracy is not acceptance.'}
    (P/'risk_veto_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));r=np.load(P/'r65_pure_inputs.npz');r65={o:r[str(o)] for o in OS}
    anchors={o:middle(o,bank,y[:o-290]) for o in OS};fb={o:features(o,bank,y[:o-290],r65) for o in OS};preds={};fits={};risks={}
    for o in EVAL+[1728]:
        pp,info,risk=fit_predict(o,bank,y[:o-290],r65,fb,anchors);fits[str(o)]=info;risks[str(o)]=risk
        for arm in ARMS:preds[f'{arm}_{o}']=pp[arm]
        print(o,info['veto_fraction'],flush=True)
    result={'plan':plan,'fits':fits,'candidates':summarize(preds,bank,y,ARMS)}
    np.savez_compressed(P/'risk_veto_predictions.npz',**preds);np.savez_compressed(P/'predicted_risk.npz',**risks)
    (P/'risk_veto_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
