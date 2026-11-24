import json
import numpy as np
import lightgbm as lgb
from scipy.special import expit,logit
from common import P,OS,H,resolved,features,load,summarize
from residual_hurdle import PARAMS
from deploy import predict
ARMS=['native_prior_feature','native_prior_offset']


def inputs(o,bank,y,r65,raw):
    p=raw[f'native_probability_{o}'] if o!=336 else raw[str(o)]
    prior=logit(np.clip(p,.005,.995))
    x=np.concatenate([features(o,bank,y,r65),prior[...,None]],-1)
    return x,prior


def main():
    y,bank,r65,anchors,raw=load();ib={o:inputs(o,bank,y[:o-290],r65,raw) for o in OS};preds={};fits={};saved={};folder=P/'prior_models';folder.mkdir(exist_ok=True)
    for arm in ARMS:
        ar={k:v.copy() for k,v in raw.items()}
        for o in OS:
            ix,ch=resolved(o)
            if not ix:continue
            X=np.stack([ib[s][0][h] for s,h in ch]).reshape(-1,ib[o][0].shape[-1]);Y=(y[np.array(ix)-290].ravel()>=3e6).astype(float)
            ip=np.stack([ib[s][1][h] for s,h in ch]).ravel()
            ds=lgb.Dataset(X,label=Y,init_score=ip if arm=='native_prior_offset' else None)
            model=lgb.train(dict(PARAMS,objective='binary'),ds,num_boost_round=60)
            z=model.predict(ib[o][0].reshape(-1,X.shape[-1]),raw_score=True,num_threads=4).reshape(H,30)
            if arm=='native_prior_offset':z+=ib[o][1]
            ar[str(o)]=expit(z);saved[f'{arm}_{o}']=ar[str(o)]
            (folder/f'{arm}_{o}.txt').write_text(model.model_to_string(),encoding='utf8')
            fits[f'{arm}_{o}']={'training_max_target':max(ix),'training_points':len(Y),'uses_initial_log_odds':arm=='native_prior_offset'};assert max(ix)<o
        for o in OS:preds[f'{arm}_{o}']=predict(o,bank,y[:o-290],ar)
    result={'plan':json.loads((P/'prior_offset_plan.json').read_text()),'fits':fits,'candidates':summarize(preds,bank,y,anchors,ARMS)}
    np.savez_compressed(P/'prior_offset_predictions.npz',**preds);np.savez_compressed(P/'prior_offset_probabilities.npz',**saved);(P/'prior_offset_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
