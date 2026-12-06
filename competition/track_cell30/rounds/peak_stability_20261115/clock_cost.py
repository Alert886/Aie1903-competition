import json
import numpy as np
import lightgbm as lgb
from common import P,OS,H,resolved,load,summarize
from residual_hurdle import inputs as mean_inputs,PARAMS
from shape_event import inputs
from deploy import predict
ARM='daily_clock_gap_weighted'


def main():
    y,bank,r65,anchor,raw=load();ib={o:mean_inputs(o,bank,y[:o-290],r65) for o in OS};fb={o:inputs(o,bank,y[:o-290],r65,'daily_clock_event') for o in OS};ar={k:v.copy() for k,v in raw.items()};preds={};fits={};saved={};folder=P/'clock_cost_models';folder.mkdir(exist_ok=True)
    for o in OS:
        ix,ch=resolved(o)
        if not ix:continue
        X=np.stack([fb[s][h] for s,h in ch]).reshape(-1,fb[o].shape[-1]);Y=y[np.array(ix)-290].ravel()
        body=np.stack([raw[f'body_{s}'][h] if s!=336 else ib[s][1][h] for s,h in ch]).ravel();tail=np.stack([raw[f'tail_prediction_{s}'][h] if s!=336 else ib[s][2][h] for s,h in ch]).ravel()
        w=((tail-body)/1e6)**2;w/=w.mean()
        model=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(X,label=(Y>=3e6).astype(float),weight=w),num_boost_round=60)
        ar[str(o)]=model.predict(fb[o].reshape(-1,X.shape[-1]),num_threads=4).reshape(H,30);saved[str(o)]=ar[str(o)]
        (folder/f'{o}.txt').write_text(model.model_to_string(),encoding='utf8');fits[str(o)]={'training_max_target':max(ix),'training_points':len(Y)};assert max(ix)<o
    for o in OS:preds[f'{ARM}_{o}']=predict(o,bank,y[:o-290],ar)
    result={'plan':json.loads((P/'clock_cost_plan.json').read_text()),'fits':fits,'candidates':summarize(preds,bank,y,anchor,[ARM])}
    np.savez_compressed(P/'clock_cost_predictions.npz',**preds);np.savez_compressed(P/'clock_cost_probabilities.npz',**saved);(P/'clock_cost_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
