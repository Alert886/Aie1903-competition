"""Scratch direct multi-horizon trees; foundation forecasts never enter training."""
import argparse,time
import lightgbm as lgb
from common import *
from cpu_models import absolute_weights

def features(history,o):
    z=np.log1p(history[:o]);shape=(289,217);b=lambda x:np.broadcast_to(x,shape)
    season=np.log1p(seasonal(history[:o],o));last=np.log1p(seasonal(history[:o],o,'naive'))
    mu=z.mean(0);sd=np.maximum(z.std(0),.15)
    columns=[season,last,last-season,b(mu),b(sd),(season-mu)/sd,
        b(z[-12:].mean(0)-mu),b(z[-48:].mean(0)-mu),b(z[-144:].mean(0)-mu),b(z[-288:].mean(0)-mu),
        b(z[-48:].std(0)),b(z[-12:].mean(0)-z[-48:].mean(0)),b(np.arange(217)[None,:]),
        b(np.arange(289)[:,None]/288)]
    phase=(o+np.arange(289))/288*2*np.pi
    for k in [1,2,3]:columns.extend([b(np.sin(k*phase)[:,None]),b(np.cos(k*phase)[:,None])])
    return np.stack(columns,-1).astype('float32'),season

def bank(history,o):
    origins=np.arange(288,o,12);hs=np.arange(0,289,6)
    mask=origins[:,None]+hs[None,:]<o;coverage=mask.sum(0);hw=len(origins)/np.maximum(coverage,1)
    x=[];y=[];base=[];weights=[]
    for oi,start in enumerate(origins):
        xx,b=features(history[:start],start);valid=hs[mask[oi]]
        x.append(xx[valid].reshape(-1,xx.shape[-1]));y.append(history[start+valid].ravel());base.append(b[valid].ravel())
        weights.append(np.repeat(hw[mask[oi]],217))
    return np.concatenate(x),np.concatenate(y),np.concatenate(base),np.concatenate(weights)

def run(origin):
    out=ROOT/f'runs/cpu/direct_tree/{origin}';out.mkdir(parents=True,exist_ok=True)
    identity={'origin':origin,'data':Data().fingerprint,'source':source_hash(['direct_tree.py','cpu_models.py','common.py'])}
    if (out/'complete.json').exists():assert read_json(out/'complete.json')['identity']==identity;return
    history=Data().values[:origin].copy();x,y,b,hw=bank(history,origin);future,fb=features(history,origin);future=future.reshape(-1,future.shape[-1])
    metric_w,_=absolute_weights(y,np.expm1(b));start=time.perf_counter();names=[]
    for power in [0.,1.]:
        target=np.log1p(y)-b
        w=hw*np.clip(metric_w*np.exp(b),.1,30)**power
        for leaves in [7,31,63]:
            name=f'directtree_w{int(power)}_l{leaves}'
            model=lgb.train({'objective':'regression_l1','learning_rate':.025,'num_leaves':leaves,'min_data_in_leaf':1500,
                'lambda_l2':100.,'max_bin':63,'num_threads':4,'verbosity':-1,'seed':42,'deterministic':True,'force_col_wise':True},
                lgb.Dataset(x,label=target,weight=w,categorical_feature=[12]),num_boost_round=300)
            (out/f'{name}.txt').write_text(model.model_to_string(),encoding='utf-8')
            for step in [100,300]:
                key=f'{name}_n{step}';p=np.maximum(np.expm1(fb+np.clip(model.predict(future,num_iteration=step).reshape(289,217),-2,2)),0)
                np.save(out/f'{key}.npy',p);names.append(key)
    write_json(out/'complete.json',{'identity':identity,'models':names,'seconds':time.perf_counter()-start,'training_samples':len(y),
        'prediction_hashes':{n:sha(out/f'{n}.npy') for n in names}})
    print('DIRECT_TREE',origin,'seconds',round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--origins',nargs='+',type=int,default=DEV);a=p.parse_args()
    for o in a.origins:run(o)
