import json
import numpy as np
import lightgbm as lgb
from scipy.ndimage import uniform_filter1d
from common import P,OS,H,resolved,features,load,summarize
from residual_hurdle import PARAMS
from deploy import predict
ARMS=['daily_clock_event','daily_forecast_shape_event']


def inputs(o,bank,y,r65,arm):
    base=features(o,bank,y,r65);b=bank[f'latest_{o}'];history=y[:o-290];extra=[];time=o+np.arange(H)
    for days in [1,2]:
        source=time-288*days;source=source-288*np.maximum(np.floor_divide(source-o,288)+1,0);assert np.all(source<o)
        valid=source>=290;value=np.broadcast_to(history.mean(0)[None],b.shape).copy();value[valid]=history[source[valid]-290]
        extra.extend([np.log(np.maximum(value,1)/np.maximum(b,1)),np.broadcast_to(valid[:,None].astype(float),b.shape)])
    if arm=='daily_forecast_shape_event':
        for forecast in [b,bank[f'quantiles_{o}'][18]]:
            for width in [13,37]:
                avg=uniform_filter1d(forecast,size=width,axis=0,mode='nearest');extra.append(np.log(np.maximum(avg,1)/np.maximum(b,1)))
            hi=forecast[np.minimum(np.arange(H)+6,H-1)];lo=forecast[np.maximum(np.arange(H)-6,0)];extra.append((hi-lo)/np.maximum(b,1))
        extra.append(np.log(np.maximum(b,1)/np.maximum(b.max(0)[None],1)))
    return np.concatenate([base,np.stack(extra,-1)],-1)


def main():
    y,bank,r65,anchors,raw=load();preds={};fits={};saved={};folder=P/'shape_models';folder.mkdir(exist_ok=True)
    for arm in ARMS:
        fb={o:inputs(o,bank,y[:o-290],r65,arm) for o in OS};ar={k:v.copy() for k,v in raw.items()}
        for o in OS:
            ix,ch=resolved(o)
            if not ix:continue
            X=np.stack([fb[s][h] for s,h in ch]).reshape(-1,fb[o].shape[-1]);Y=(y[np.array(ix)-290].ravel()>=3e6).astype(float)
            model=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(X,label=Y),num_boost_round=60)
            ar[str(o)]=model.predict(fb[o].reshape(-1,X.shape[-1]),num_threads=4).reshape(H,30);saved[f'{arm}_{o}']=ar[str(o)]
            (folder/f'{arm}_{o}.txt').write_text(model.model_to_string(),encoding='utf8')
            fits[f'{arm}_{o}']={'training_max_target':max(ix),'training_points':len(Y),'features':X.shape[-1]};assert max(ix)<o
        for o in OS:preds[f'{arm}_{o}']=predict(o,bank,y[:o-290],ar)
    result={'plan':json.loads((P/'shape_event_plan.json').read_text()),'fits':fits,'candidates':summarize(preds,bank,y,anchors,ARMS)}
    np.savez_compressed(P/'shape_event_predictions.npz',**preds);np.savez_compressed(P/'shape_event_probabilities.npz',**saved);(P/'shape_event_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
