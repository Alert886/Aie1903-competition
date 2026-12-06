"""Use the same model version on held-out past calibration and deployment."""
import json
import numpy as np
import lightgbm as lgb
from scipy.special import expit
from scipy.optimize import isotonic_regression
from common import P,OS,H,EVAL,resolved,features,middle,load,summarize
from residual_hurdle import inputs,PARAMS
from event_calibration import EDGES
ARMS=['same_model_uncalibrated','same_model_day_calibrated']


def maps(prob,body,tail,target,current):
    group=np.clip(np.searchsorted(EDGES,prob,side='right')-1,0,len(EDGES)-2)
    xx=[];freq=[];fw=[];sv=[];sw=[]
    for k in range(len(EDGES)-1):
        use=group==k;n=int(use.sum())
        if not n:continue
        gap=tail[use]-body[use];den=np.sum(gap**2)
        xx.append(float(prob[use].mean()));freq.append((np.sum(target[use]>=3e6)+.5)/(n+1));fw.append(n)
        sv.append(float(np.sum(gap*(target[use]-body[use]))/den));sw.append(float(den))
    fp=isotonic_regression(freq,weights=fw).x
    sw=np.array(sw);sp=np.clip(isotonic_regression(sv,weights=sw/sw.mean()).x,0,1)
    return [np.interp(current,xx,fp),np.interp(current,xx,sp)],{'x':xx,'frequency':fp.tolist(),'severity':sp.tolist()}


def fit_origin(o,bank,y,r65,anchor,fb,ib,save=True):
    ix,ch=resolved(o);ix=np.array(ix);cut=o-288
    if not len(ix):return {arm:anchor.copy() for arm in ARMS},{'fallback':True,'reason':'no earlier resolved rows'}
    train=ix<cut;cal=~train;Y=y[ix-290].ravel();rowmask=np.repeat(train,30);cmask=np.repeat(cal,30);event=Y>=3e6
    if rowmask.sum()<300 or (rowmask&event).sum()<20:
        return {arm:anchor.copy() for arm in ARMS},{'fallback':True,'reason':'insufficient earlier-day training events'}
    X=np.stack([fb[s][h] for s,h in ch]).reshape(-1,fb[o].shape[-1]);xp=fb[o].reshape(-1,X.shape[-1])
    params=dict(PARAMS)
    classifier=lgb.train(dict(params,objective='binary'),lgb.Dataset(X[rowmask],label=event[rowmask].astype(float)),num_boost_round=60)
    tailmodel=lgb.train(params,lgb.Dataset(X[rowmask&event],label=Y[rowmask&event]/1e6),num_boost_round=60)
    pi=classifier.predict(xp,num_threads=4).reshape(H,30);tail=np.maximum(tailmodel.predict(xp,num_threads=4).reshape(H,30)*1e6,3e6)
    cp=classifier.predict(X[cmask],num_threads=4);ct=np.maximum(tailmodel.predict(X[cmask],num_threads=4)*1e6,3e6)
    cb=np.stack([ib[s][1][h] for s,h in ch]).ravel()[cmask]
    calibrated,knots=maps(cp,cb,ct,Y[cmask],pi)
    b=bank[f'latest_{o}'];body=ib[o][1]
    from asymmetric import masses
    mass,_=masses(o,bank,y,'group');native=(mass*bank[f'quantiles_{o}']).sum(0)
    mid=middle(o,bank,y);gate=expit(np.log(np.maximum(b,1)/1e6)/.35)**2
    def action(p):return mid+.25*gate*np.clip((1-p)*body+p*tail-native,-.2*b,.2*b)
    preds={'same_model_uncalibrated':action(pi),'same_model_day_calibrated':.5*action(calibrated[0])+.5*action(calibrated[1])}
    info={'fallback':False,'training_max_target':int(ix[train].max()),'calibration_min_target':int(ix[cal].min()),'calibration_max_target':int(ix[cal].max()),'training_points':int(rowmask.sum()),'training_events':int((rowmask&event).sum()),'calibration_points':int(cmask.sum()),'knots':knots}
    assert info['training_max_target']<info['calibration_min_target'] and info['calibration_max_target']<o
    if save:
        folder=P/'frozen_models';folder.mkdir(exist_ok=True)
        for name,model in [('classifier',classifier),('tail',tailmodel)]: (folder/f'{o}_{name}.txt').write_text(model.model_to_string(),encoding='utf8')
    return preds,info


def main():
    y,bank,r65,anchors,_=load();fb={o:features(o,bank,y[:o-290],r65) for o in OS};ib={o:inputs(o,bank,y[:o-290],r65) for o in OS};preds={};fits={}
    for o in OS:
        pp,info=fit_origin(o,bank,y[:o-290],r65,anchors[f'balanced_event_calibration_{o}'],fb,ib)
        for arm,p in pp.items():preds[f'{arm}_{o}']=p
        fits[str(o)]=info;print('frozen fit',o,'fallback',info['fallback'],flush=True)
    result={'plan':json.loads((P/'frozen_calibration_plan.json').read_text()),'fits':fits,'candidates':summarize(preds,bank,y,anchors,ARMS)}
    np.savez_compressed(P/'frozen_calibration_predictions.npz',**preds);(P/'frozen_calibration_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
