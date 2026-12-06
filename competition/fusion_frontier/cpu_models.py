"""Prefix-only harmonic, boosted-tree and historical-analogue experiments."""
import argparse,time,importlib.metadata as md
import numpy as np
from common import *

def features(history,origin):
    assert len(history)==origin
    c,t=cache('chronos',origin),cache('timesfm',origin);p=.5*(c+t)
    log=np.log1p(history);mu=log.mean(0);sd=np.maximum(log.std(0),.15)
    season=np.log1p(seasonal(history,origin));last=np.log1p(seasonal(history,origin,'naive'))
    phase=(origin+np.arange(289))%288/288*2*np.pi
    b=lambda a:np.broadcast_to(a,p.shape)
    lp=np.log1p(p)
    columns=[lp,b(mu),b(sd),(lp-mu)/sd,np.log1p(c)-np.log1p(t),season-lp,last-lp,
        b(log[-12:].mean(0)-mu),b(log[-72:].mean(0)-mu),b(log[-288:].mean(0)-mu),
        b(log[-12:].std(0)),b(np.arange(289)[:,None]/288),b(np.arange(217)[None,:])]
    for k in [1,2,3]:columns.extend([b(np.sin(k*phase)[:,None]),b(np.cos(k*phase)[:,None])])
    return np.stack(columns,-1).astype('float32')

def historical_bank(history,origin):
    times,pairs=matured(history,origin)
    origins=sorted({v[0] for v in pairs.values()})
    feat={o:features(history[:o],o) for o in origins}
    pred={o:raw(o) for o in origins}
    x=np.stack([feat[pairs[t][0]][pairs[t][1]] for t in times])
    p=np.stack([pred[pairs[t][0]][pairs[t][1]] for t in times])
    return x,history[times],p,times

def absolute_weights(y,p):
    m=metrics(y,p);w=np.full_like(y,1/m['MAE'])+100/(y*m['MAPE'])
    for key,threshold in [('M3',3e5),('M6',1e6)]:
        mask=y>=threshold;w+=mask*100/(y*mask.mean()*m[key])
    return w,m['RMSE']**2

def ridge_predictions(history,origin):
    _,y,p,times=historical_bank(history,origin)
    residual=np.log1p(y)-np.log1p(p)
    clock=np.array([.5*np.median(residual[times%288==s]) for s in range(288)])
    residual=residual-clock[times%288,None]
    def design(ts,k):
        phase=ts/288*2*np.pi
        return np.column_stack([np.ones(len(ts))]+[f(j*phase) for j in range(1,k+1) for f in [np.sin,np.cos]])
    out={};states={}
    for k in [0,2,4]:
        x=design(times,k);xx=design(origin+np.arange(289),k)
        for strength in [100.,500.,2000.]:
            beta=np.zeros((x.shape[1],217))
            for _ in range(5):
                err=residual-x@beta;w=1/np.maximum(np.abs(err),.2)
                a=np.einsum('ti,tc,tj->cij',x,w,x)+strength*np.eye(x.shape[1])[None]
                rhs=np.einsum('ti,tc->ci',x,w*residual)
                beta=np.linalg.solve(a,rhs[...,None])[...,0].T
            name=f'ridge_h{k}_reg{int(strength)}'
            delta=np.clip(xx@beta,-.5,.5)
            out[name]=enhanced(origin)*np.exp(delta);states[name]=beta
    return out,states

def tree_predictions(history,origin,outdir):
    import lightgbm as lgb
    x,y,p,times=historical_bank(history,origin)
    x=x.reshape(-1,x.shape[-1]);y=y.ravel();p=p.ravel()
    target=np.clip(np.log1p(y)-np.log1p(p),-3,3)
    future=features(history,origin);future=future.reshape(-1,future.shape[-1]);current=raw(origin)
    weights,r2=absolute_weights(y,p)
    out={}
    for leaves in [7,15,31]:
        for loss in ['regression_l1','five_metric']:
            def objective(pred,train):
                pp=(p+1)*np.exp(np.clip(pred,-3,3));e=pp-1-y;eps=.02*y+1000
                norm=np.sqrt(e*e+eps*eps)
                grad=(weights*e/norm+e/r2)*pp
                hess=(weights*eps*eps/(norm**3)+1/r2)*pp*pp
                return grad,np.maximum(hess,1e-4)
            params={'objective':objective if loss=='five_metric' else loss,'learning_rate':.025,
                    'num_leaves':leaves,'min_data_in_leaf':800,'lambda_l2':20.,'max_bin':63,
                    'verbosity':-1,'num_threads':4,'seed':42,'deterministic':True,'force_col_wise':True}
            sample_weight=None if loss=='five_metric' else np.clip(weights*(p+1),.1,30)
            train=lgb.Dataset(x,label=target,weight=sample_weight,categorical_feature=[12])
            model=lgb.train(params,train,num_boost_round=240)
            for rounds in [60,120,240]:
                name=f'gbm_{loss}_l{leaves}_n{rounds}'
                corr=model.predict(future,num_iteration=rounds).reshape(289,217)
                out[name]=np.maximum(np.expm1(np.log1p(current)+np.clip(corr,-1,1)),0)
            (outdir/f'gbm_{loss}_l{leaves}.txt').write_text(model.model_to_string(),encoding='utf-8')
    return out

def analog_predictions(history,origin):
    from scipy.spatial.distance import cdist
    log=np.log1p(history);lookback=48
    origins=np.arange(lookback,origin-289+1,12)
    assert len(origins)>0 and origins[-1]+289<=origin
    def descriptor(seq,origins):
        center=seq.mean(-1);scaled=seq-center[...,None]
        # Six 40-minute blocks retain shape and recent level while allowing cross-cell neighbours.
        shape=scaled.reshape(*scaled.shape[:-1],6,8).mean(-1)
        phase=origins/288*2*np.pi
        return np.concatenate([shape,np.broadcast_to(2*np.sin(phase),center.shape)[...,None],
                               np.broadcast_to(2*np.cos(phase),center.shape)[...,None]],-1),center
    contexts=np.stack([log[o-lookback:o].T for o in origins])
    xx,mu=descriptor(contexts,origins[:,None]);xx=xx.reshape(-1,8)
    future=np.stack([log[o:o+289].T for o in origins])-mu[...,None]
    future=future.reshape(-1,289)
    query,level=descriptor(log[origin-lookback:origin].T,np.array(origin))
    dist=cdist(query,xx,'sqeuclidean')
    out={}
    indexes=np.argsort(dist,axis=1)[:,:128]
    for k in [8,32,128]:
        ids=indexes[:,:k];d=np.take_along_axis(dist,ids,axis=1)
        w=np.exp(-(d-d[:,:1])/max(float(np.median(d[:,-1])),.1));w/=w.sum(1,keepdims=True)
        pred=np.einsum('ck,ckh->ch',w,future[ids])+level[:,None]
        out[f'analog_k{k}']=np.maximum(np.expm1(pred.T),0)
    return out

def run(origin,family):
    data=Data();history=data.values[:origin].copy();dest=ROOT/f'runs/cpu/{family}/{origin}';dest.mkdir(parents=True,exist_ok=True)
    identity={'data':data.fingerprint,'origin':origin,'family':family,'code':source_hash(['cpu_models.py','common.py','protocol.json'])}
    if (dest/'complete.json').exists():
        assert read_json(dest/'complete.json')['identity']==identity;return
    start=time.perf_counter()
    if family=='ridge':predictions,states=ridge_predictions(history,origin);np.savez_compressed(dest/'states.npz',**states)
    elif family=='tree':predictions=tree_predictions(history,origin,dest)
    else:predictions=analog_predictions(history,origin)
    for name,p in predictions.items():
        assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all();np.save(dest/f'{name}.npy',p)
    write_json(dest/'complete.json',{'identity':identity,'seconds':time.perf_counter()-start,'models':list(predictions),
        'versions':{n:md.version(n) for n in ['numpy','scipy','lightgbm']},'prediction_hashes':{n:sha(dest/f'{n}.npy') for n in predictions}})
    print(family,origin,'COMPLETE',len(predictions),'seconds',round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--origins',type=int,nargs='+',default=DEV);parser.add_argument('--families',nargs='+',default=['ridge','tree','analog']);a=parser.parse_args()
    for family in a.families:
        for origin in a.origins:run(origin,family)
