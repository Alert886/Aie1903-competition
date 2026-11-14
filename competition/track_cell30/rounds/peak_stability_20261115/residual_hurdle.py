"""Fixed conditional-mean residual ablations, fitted chronologically."""
import json
import numpy as np
import lightgbm as lgb
from common import P,PREV,OS,H,EVAL,resolved,masses,features,load,summarize
from deploy import predict
ARMS=['control','tail_residual','body_residual','both_residual']
PARAMS={'objective':'regression','num_leaves':4,'max_depth':2,'min_data_in_leaf':300,'learning_rate':.03,'lambda_l2':20,'num_threads':4,'seed':1903,'verbosity':-1,'deterministic':True,'force_col_wise':True}


def inputs(o,bank,y,r65):
    b=bank[f'latest_{o}'];q=bank[f'quantiles_{o}'];mass,_=masses(o,bank,y,'group');mask=q>=3e6;prob=(mass*mask).sum(0)
    body=np.divide((mass*q*~mask).sum(0),1-prob,out=np.minimum(b,3e6).copy(),where=1-prob>1e-8)
    tail=np.divide((mass*q*mask).sum(0),prob,out=np.maximum(q[-1],3e6).copy(),where=prob>1e-8)
    scale=np.maximum(b,1e6)
    x=np.concatenate([features(o,bank,y,r65),np.log(np.maximum(body,1)/scale)[...,None],np.log(tail/scale)[...,None]],-1)
    return x,body,tail,scale


def main():
    y,bank,r65,anchor,raw=load();ib={o:inputs(o,bank,y[:o-290],r65) for o in OS};learned={};fits={};folder=P/'residual_models';folder.mkdir(exist_ok=True)
    for o in OS:
        if o==336:continue
        ix,ch=resolved(o);Y=y[np.array(ix)-290].ravel();X=np.stack([ib[s][0][h] for s,h in ch]).reshape(-1,ib[o][0].shape[-1]);scale=np.stack([ib[s][3][h] for s,h in ch]).ravel();fitinfo={}
        assert max(ix)<o
        for name,j,mask in [('body',1,Y<3e6),('tail',2,Y>=3e6)]:
            native=np.stack([ib[s][j][h] for s,h in ch]).ravel();z=(Y-native)/scale;weights=(scale[mask]/1e6)**2;weights/=weights.mean()
            model=lgb.train(PARAMS,lgb.Dataset(X[mask],label=z[mask],weight=weights),num_boost_round=60)
            pred=ib[o][j]+ib[o][3]*model.predict(ib[o][0].reshape(-1,X.shape[-1]),num_threads=4).reshape(H,30)
            pred=np.clip(pred,1,3e6) if name=='body' else np.maximum(pred,3e6)
            learned[f'{name}_{o}']=pred
            (folder/f'{o}_{name}.txt').write_text(model.model_to_string(),encoding='utf8')
            fitinfo[name]={'rows':int(mask.sum()),'max_training_target':max(ix),'min_training_target':min(ix),'scale':'max(parent,1m)','weights':'scale^2 normalized to mean1'}
        fits[str(o)]=fitinfo;print('fitted',o,flush=True)
    preds={}
    for arm in ARMS:
        ar={k:v.copy() for k,v in raw.items()}
        for o in OS:
            if o==336:continue
            if arm in ['body_residual','both_residual']:ar[f'body_{o}']=learned[f'body_{o}']
            if arm in ['tail_residual','both_residual']:ar[f'tail_prediction_{o}']=learned[f'tail_{o}']
        for o in OS:
            pp=predict(o,bank,y[:o-290],ar);preds[f'{arm}_{o}']=pp
            if arm=='control':np.testing.assert_allclose(pp,anchor[f'balanced_event_calibration_{o}'],rtol=0,atol=1e-7)
    result={'arms':ARMS,'params':PARAMS,'rounds':60,'fits':fits,'candidates':summarize(preds,bank,y,anchor,ARMS)}
    np.savez_compressed(P/'residual_hurdle_predictions.npz',**preds);np.savez_compressed(P/'conditional_means.npz',**learned)
    (P/'residual_hurdle_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
