import json
import numpy as np
import lightgbm as lgb
from scipy.special import expit
from common import P,OS,H,resolved,masses,middle,features,load,summarize
from residual_hurdle import PARAMS
ARMS=['multistate_raw','multistate_prior_calibrated'];CUTS=np.array([3e5,1e6,3e6])


def state_means(o,bank,y,raw):
    q=bank[f'quantiles_{o}'];mass,_=masses(o,bank,y,'group');ix=np.searchsorted(CUTS,q,side='right');means=[];probs=[]
    for j,default in enumerate([1.5e5,6.5e5,2e6,4e6]):
        mask=ix==j;w=(mass*mask).sum(0);v=np.divide((mass*q*mask).sum(0),w,out=np.full((H,30),default),where=w>1e-8)
        if j==3 and o!=336:v=raw[f'tail_prediction_{o}'].copy()
        means.append(v);probs.append(w)
    return np.stack(means,-1),np.stack(probs,-1),(mass*q).sum(0)


def calibrate(o,prob,y):
    ix,ch=resolved(o);pairs=[(i,s,h) for i,(s,h) in zip(ix,ch) if s>=625]
    if not pairs:return prob[o].copy(),{'fitted':False}
    pp=np.stack([prob[s][h] for i,s,h in pairs]).reshape(-1,4)
    label=np.searchsorted(CUTS,np.stack([y[i-290] for i,s,h in pairs]).ravel(),side='right')
    count=np.bincount(label,minlength=4);pred=pp.sum(0);ratio=(count+pred)/(2*np.maximum(pred,1e-8))
    out=prob[o]*ratio;out/=out.sum(-1,keepdims=True)
    return out,{'fitted':True,'max_target':max(i for i,s,h in pairs),'ratios':ratio.tolist(),'counts':count.tolist(),'predicted_mass':pred.tolist()}


def main():
    y,bank,r65,anchor,raw=load();fb={o:features(o,bank,y[:o-290],r65) for o in OS};sb={o:state_means(o,bank,y[:o-290],raw) for o in OS};pb={};preds={};fits={};folder=P/'state_models';folder.mkdir(exist_ok=True)
    for o in OS:
        ix,ch=resolved(o)
        if not ix:pb[o]=sb[o][1];continue
        X=np.stack([fb[s][h] for s,h in ch]).reshape(-1,fb[o].shape[-1]);Y=np.searchsorted(CUTS,y[np.array(ix)-290].ravel(),side='right')
        model=lgb.train(dict(PARAMS,objective='multiclass',num_class=4),lgb.Dataset(X,label=Y),num_boost_round=60)
        pb[o]=model.predict(fb[o].reshape(-1,X.shape[-1]),num_threads=4).reshape(H,30,4)
        (folder/f'{o}.txt').write_text(model.model_to_string(),encoding='utf8');fits[str(o)]={'training_max_target':max(ix),'training_points':len(Y)};assert max(ix)<o
    for o in OS:
        b=bank[f'latest_{o}'];mid=middle(o,bank,y[:o-290]);gate=expit(np.log(np.maximum(b,1)/1e6)/.35)**2
        cp,info=calibrate(o,pb,y[:o-290]);fits.setdefault(str(o),{})['calibration']=info
        for arm,pi in [('multistate_raw',pb[o]),('multistate_prior_calibrated',cp)]:
            if o==336:preds[f'{arm}_{o}']=anchor[f'balanced_event_calibration_{o}'].copy();continue
            mu=(pi*sb[o][0]).sum(-1);preds[f'{arm}_{o}']=mid+.25*gate*np.clip(mu-sb[o][2],-.2*b,.2*b)
    result={'plan':json.loads((P/'multistate_plan.json').read_text()),'fits':fits,'candidates':summarize(preds,bank,y,anchor,ARMS)}
    np.savez_compressed(P/'multistate_predictions.npz',**preds);np.savez_compressed(P/'state_probabilities.npz',**{str(o):v for o,v in pb.items()});(P/'multistate_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
