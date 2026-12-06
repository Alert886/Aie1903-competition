"""Direct unconditional stop-loss expectation, with L2/Tweedie ablation."""
import json
import numpy as np
import lightgbm as lgb
from scipy.special import expit
from common import P,OS,H,resolved,masses,middle,features,load,summarize
from residual_hurdle import PARAMS
ARMS=['stoploss_l2_excess','stoploss_tweedie_excess','stoploss_tweedie_both']


def inputs(o,bank,y,r65):
    mass,_=masses(o,bank,y,'group');q=bank[f'quantiles_{o}'];cap=(mass*np.minimum(q,3e6)).sum(0);excess=(mass*np.maximum(q-3e6,0)).sum(0)
    x=np.concatenate([features(o,bank,y,r65),np.log1p(excess/1e6)[...,None],(cap/1e6)[...,None]],-1)
    return x,cap,excess


def main():
    y,bank,r65,anchors,_=load();ib={o:inputs(o,bank,y[:o-290],r65) for o in OS};learned={};fits={};preds={};folder=P/'stoploss_models';folder.mkdir(exist_ok=True)
    for o in OS:
        ix,ch=resolved(o)
        if not ix:
            for arm in ARMS:preds[f'{arm}_{o}']=anchors[f'balanced_event_calibration_{o}'].copy()
            continue
        X=np.stack([ib[s][0][h] for s,h in ch]).reshape(-1,ib[o][0].shape[-1]);Y=y[np.array(ix)-290].ravel();xp=ib[o][0].reshape(-1,X.shape[-1]);out={}
        for name,objective in [('l2','regression'),('tweedie','tweedie')]:
            params=dict(PARAMS,objective=objective)
            if objective=='tweedie':params['tweedie_variance_power']=1.5
            model=lgb.train(params,lgb.Dataset(X,label=np.maximum(Y-3e6,0)/1e6),num_boost_round=60)
            out[name]=np.maximum(model.predict(xp,num_threads=4).reshape(H,30)*1e6,0)
            (folder/f'{o}_{name}.txt').write_text(model.model_to_string(),encoding='utf8')
        scale=np.stack([np.maximum(bank[f'latest_{s}'][h],1e6) for s,h in ch]).ravel();prior=np.stack([ib[s][1][h] for s,h in ch]).ravel();w=(scale/1e6)**2;w/=w.mean()
        capmodel=lgb.train(PARAMS,lgb.Dataset(X,label=(np.minimum(Y,3e6)-prior)/scale,weight=w),num_boost_round=60)
        out['cap']=np.clip(ib[o][1]+np.maximum(bank[f'latest_{o}'],1e6)*capmodel.predict(xp,num_threads=4).reshape(H,30),1,3e6)
        (folder/f'{o}_cap.txt').write_text(capmodel.model_to_string(),encoding='utf8')
        b=bank[f'latest_{o}'];base=middle(o,bank,y[:o-290]);g=expit(np.log(np.maximum(b,1)/1e6)/.35)**2;native=ib[o][1]+ib[o][2]
        means={'stoploss_l2_excess':ib[o][1]+out['l2'],'stoploss_tweedie_excess':ib[o][1]+out['tweedie'],'stoploss_tweedie_both':out['cap']+out['tweedie']}
        for arm,mu in means.items():preds[f'{arm}_{o}']=base+.25*g*np.clip(mu-native,-.2*b,.2*b)
        for name,v in out.items():learned[f'{name}_{o}']=v
        fits[str(o)]={'training_max_target':max(ix),'training_points':len(Y),'events':int(np.sum(Y>=3e6))};assert max(ix)<o
    result={'plan':json.loads((P/'stoploss_plan.json').read_text()),'fits':fits,'candidates':summarize(preds,bank,y,anchors,ARMS)}
    np.savez_compressed(P/'stoploss_predictions.npz',**preds);np.savez_compressed(P/'stoploss_means.npz',**learned);(P/'stoploss_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
