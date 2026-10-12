"""Registered follow-up: stronger regularization, recency and loss weighting.

The first tree screen picked shallow weighted-L1 trees. This expands those
mechanisms using development folds only; no confirmation labels are read.
"""
import argparse,time
import lightgbm as lgb
from common import *
from cpu_models import features,historical_bank,absolute_weights

def run(origin):
    out=ROOT/f'runs/cpu/tree_refine/{origin}';out.mkdir(parents=True,exist_ok=True)
    ident={'source':source_hash(['tree_refine.py','cpu_models.py','common.py']), 'origin':origin,'data':Data().fingerprint}
    if (out/'complete.json').exists():assert read_json(out/'complete.json')['identity']==ident;return
    h=Data().values[:origin].copy();x,y,p,times=historical_bank(h,origin)
    x=x.reshape(-1,x.shape[-1]);y=y.ravel();p=p.ravel();target=np.clip(np.log1p(y)-np.log1p(p),-3,3)
    future=features(h,origin);future=future.reshape(-1,future.shape[-1]);current=raw(origin)
    w,_=absolute_weights(y,p);recency=np.repeat((times-times.min())/max(np.ptp(times),1),217)
    start=time.perf_counter();names=[]
    for power in [0.,.5,1.]:
        for recent in [0.,2.]:
            for leaf in [1000,4000]:
                name=f'gbmr_p{power}_r{recent}_leaf{leaf}'
                weight=np.clip(w*(p+1),.1,30)**power*(1+recent*recency)
                d=lgb.Dataset(x,label=target,weight=weight,categorical_feature=[12])
                model=lgb.train({'objective':'regression_l1','learning_rate':.025,'num_leaves':7,
                    'min_data_in_leaf':leaf,'lambda_l2':100.,'max_bin':63,'verbosity':-1,'num_threads':4,
                    'seed':42,'deterministic':True,'force_col_wise':True},d,num_boost_round=240)
                (out/f'{name}.txt').write_text(model.model_to_string(),encoding='utf-8')
                for rounds in [120,240]:
                    key=f'{name}_n{rounds}';corr=model.predict(future,num_iteration=rounds).reshape(289,217)
                    pred=np.maximum(np.expm1(np.log1p(current)+np.clip(corr,-1,1)),0)
                    np.save(out/f'{key}.npy',pred);names.append(key)
    write_json(out/'complete.json',{'identity':ident,'models':names,'seconds':time.perf_counter()-start,
        'prediction_hashes':{n:sha(out/f'{n}.npy') for n in names}})
    print('TREE_REFINE',origin,'seconds',round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--origins',nargs='+',type=int,default=DEV);a=p.parse_args()
    for o in a.origins:run(o)
