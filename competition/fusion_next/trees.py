"""Prefix-only residual adapters with relative-target loss and matured-error features."""
import argparse,time
import lightgbm as lgb
from scipy.ndimage import uniform_filter1d
from support import *
from common import matured,seasonal
from cpu_models import features,absolute_weights


def extra(history,origin):
    x=features(history,origin);p=raw(origin);log=np.log1p(history);lp=np.log1p(p)
    b=lambda a:np.broadcast_to(a,p.shape)
    cols=[x]
    for size in [3,13,37]:
        sm=uniform_filter1d(lp,size=size,axis=0,mode='nearest')
        cols.append((sm-lp)[...,None])
    cols.append(np.gradient(lp,axis=0)[...,None])
    for count in [36,144,288]:
        recent=log[-count:]
        for q in [.1,.5,.9]:cols.append(b(np.quantile(recent,q,axis=0))[...,None]-lp[...,None])
    # Errors have become observable by this feature origin, never after it.
    bias=np.zeros(217);spread=np.zeros(217);relative=np.zeros(217)
    if origin>288:
        times,pairs=matured(history,origin)
        cache={o:raw(o) for o in {v[0] for v in pairs.values()}}
        pred=np.stack([cache[pairs[t][0]][pairs[t][1]] for t in times]);truth=history[times]
        errors=np.log1p(truth)-np.log1p(pred)
        bias=np.median(errors,axis=0);spread=np.std(errors,axis=0)
        w=np.sqrt(1/np.maximum(truth,1));relative=(w*errors).sum(0)/w.sum(0)
    for a in [bias,spread,relative]:cols.append(b(a)[...,None])
    return np.concatenate(cols,axis=-1).astype('float32')


def bank(history,origin):
    times,pairs=matured(history,origin);os=sorted({v[0] for v in pairs.values()})
    fx={o:extra(history[:o],o) for o in os};fp={o:raw(o) for o in os}
    x=np.stack([fx[pairs[t][0]][pairs[t][1]] for t in times])
    p=np.stack([fp[pairs[t][0]][pairs[t][1]] for t in times])
    return x,history[times],p,times


def run(origin):
    root=ROOT/f'runs/trees/{origin}';root.mkdir(parents=True,exist_ok=True)
    if (root/'complete.json').exists():return
    start=time.perf_counter();history=Data().values[:origin].copy();x,y,p,t=bank(history,origin)
    future=extra(history,origin);fx=future.reshape(-1,future.shape[-1]);now=raw(origin)
    x=x.reshape(-1,x.shape[-1]);y=y.ravel();p=p.ravel();w,r2=absolute_weights(y,p)
    records=[]
    for objective in ['linear_l1','linear_five','log_quantile40','log_l1']:
        for leaves in [7,15,31]:
            target=np.clip(y/(p+1)-1,-.99,3) if objective.startswith('linear') else np.clip(np.log1p(y)-np.log1p(p),-3,3)
            def five(pred,dataset):
                estimate=(p+1)*(1+pred);e=estimate-y;eps=.025*y+1000
                norm=np.sqrt(e*e+eps*eps);rr=max(float(np.sqrt(np.mean(e*e))),1)*np.sqrt(r2)
                grad=(w*e/norm+e/rr)*(p+1)
                hess=(w*eps*eps/(norm**3)+1/rr)*(p+1)**2
                return grad,np.maximum(hess,1e-4)
            params={'objective':five if objective=='linear_five' else ('quantile' if objective=='log_quantile40' else 'regression_l1'),
                'alpha':.4,'learning_rate':.025,'num_leaves':leaves,'min_data_in_leaf':1500,'lambda_l2':100.,
                'max_bin':127,'verbosity':-1,'num_threads':4,'seed':42,'deterministic':True,'force_col_wise':True}
            weight=None if objective=='linear_five' else np.clip(w*(p+1),.05,50.)
            model=lgb.train(params,lgb.Dataset(x,label=target,weight=weight,categorical_feature=[12]),num_boost_round=300)
            name=f'{objective}_l{leaves}';(root/f'{name}.txt').write_text(model.model_to_string(),encoding='utf-8')
            for step in [60,150,300]:
                d=model.predict(fx,num_iteration=step).reshape(289,217)
                pred=(now+1)*(1+np.clip(d,-.6,1.))-1 if objective.startswith('linear') else np.expm1(np.log1p(now)+np.clip(d,-1,1))
                key=f'{name}_n{step}';np.save(root/f'{key}.npy',np.maximum(pred,0));records.append(key)
    write_json(root/'complete.json',{'models':records,'seconds':time.perf_counter()-start,'data':Data().fingerprint,
        'source_sha256':sha(__file__),'past_features_only':True})
    print('TREES',origin,'completed',len(records),time.perf_counter()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--origins',nargs='+',type=int,default=DEV);args=p.parse_args()
    for origin in args.origins:run(origin)
