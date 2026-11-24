import json
import numpy as np
import lightgbm as lgb
from scipy.special import expit
from common import P,OS,H,resolved,features,load,summarize
from residual_hurdle import inputs,PARAMS
from deploy import predict
ARMS=['gap_weighted_event','action_weighted_event']


def main():
    y,bank,r65,anchors,raw=load();ib={o:inputs(o,bank,y[:o-290],r65) for o in OS};fb={o:features(o,bank,y[:o-290],r65) for o in OS};preds={};fits={};saved={};folder=P/'cost_models';folder.mkdir(exist_ok=True)
    for arm in ARMS:
        ar={k:v.copy() for k,v in raw.items()}
        for o in OS:
            ix,ch=resolved(o)
            if not ix:continue
            X=np.stack([fb[s][h] for s,h in ch]).reshape(-1,fb[o].shape[-1]);Y=y[np.array(ix)-290].ravel()
            body=np.stack([raw[f'body_{s}'][h] if s!=336 else ib[s][1][h] for s,h in ch]).ravel()
            tail=np.stack([raw[f'tail_prediction_{s}'][h] if s!=336 else ib[s][2][h] for s,h in ch]).ravel()
            b=np.stack([bank[f'latest_{s}'][h] for s,h in ch]).ravel();w=((tail-body)/1e6)**2
            if arm=='action_weighted_event':w*=expit(np.log(np.maximum(b,1)/1e6)/.35)**4
            w/=w.mean();assert np.isfinite(w).all() and (w>0).all() and max(ix)<o
            model=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(X,label=(Y>=3e6).astype(float),weight=w),num_boost_round=60)
            ar[str(o)]=model.predict(fb[o].reshape(-1,X.shape[-1]),num_threads=4).reshape(H,30)
            saved[f'{arm}_{o}']=ar[str(o)]
            (folder/f'{arm}_{o}.txt').write_text(model.model_to_string(),encoding='utf8')
            fits[f'{arm}_{o}']={'training_max_target':max(ix),'training_points':len(Y),'effective_weight_sample_size':float(w.sum()**2/(w*w).sum()),'max_weight':float(w.max())}
        for o in OS:preds[f'{arm}_{o}']=predict(o,bank,y[:o-290],ar)
    result={'plan':json.loads((P/'cost_event_plan.json').read_text()),'fits':fits,'candidates':summarize(preds,bank,y,anchors,ARMS)}
    np.savez_compressed(P/'cost_event_predictions.npz',**preds);np.savez_compressed(P/'cost_event_probabilities.npz',**saved);(P/'cost_event_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
