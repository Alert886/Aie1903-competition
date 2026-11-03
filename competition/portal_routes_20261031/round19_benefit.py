"""Predict normalized loss changes of candidate actions using mature OOF outcomes."""
from round19_core import *
import lightgbm as lgb,time,argparse

def losses(y,b,p,w):
    e=abs(b-y);delta=abs(p-y)-e;den=w.sum();terms=[delta/max((w*e).sum()/den,1e-8)]
    mse=(w*e**2).sum()/den
    terms.append(((p-y)**2-e**2)/max(2*mse,1e-8))
    for mask in [y>0,y>=1e4,y>=1e5]:
        # Normalization includes mask mass; the weighted mean is a metric ratio change.
        scale=(w*mask*e/np.maximum(y,1)).sum()/den
        terms.append(mask*delta/np.maximum(y,1)/max(scale,1e-8))
    return np.stack(terms,-1).mean(-1)

def action_features(x,z,j):
    n=x.shape[0]
    return np.concatenate([x,z,np.full((n,1),j/5,dtype='float32')],axis=1)

def run(strength,objective):
    d=Data();aa={o:load(o) for o in ALL};zz={o:basis(a) for o,a in aa.items()};xx={o:features(d,o,a) for o,a in aa.items()}
    name=f'benefit_s{strength}_{objective}';folder=OUT/'models'/name;folder.mkdir(parents=True,exist_ok=True)
    outputs={k:{} for k in ['hard','soft']};records=[];start=time.monotonic()
    for o in ALL:
        active=support(o)
        if not active.any():
            for ps in outputs.values():ps[o]=aa[o]['b'].copy()
            continue
        batch=mature(d,aa,zz,xx,o);y,b,z,x,tt=[batch[k] for k in ['y','b','z','x','t']]
        _,ix,count=np.unique(tt,return_inverse=True,return_counts=True);w=np.broadcast_to(1/count[ix,None],b.shape)
        xf=x.reshape(-1,x.shape[-1]);zf=z.reshape(-1,6);rng=np.random.default_rng(42)
        xs=[];ys=[];ws=[]
        # Same point sample for each action makes action comparisons less noisy.
        ids=rng.choice(b.size,min(40000,b.size),replace=False)
        for j in range(6):
            p=np.maximum(b*(1+strength*z[...,j]),1)
            cost=losses(y,b,p,w).ravel()[ids]
            xs.append(action_features(xf[ids],zf[ids],j));ys.append(cost);ws.append(w.ravel()[ids])
        train_x=np.concatenate(xs);train_y=np.concatenate(ys);weights=np.concatenate(ws)
        binary=objective in ['binary','weighted_binary']
        if objective=='weighted_binary':weights=weights*np.minimum(abs(train_y),np.quantile(abs(train_y),.99))
        if binary:train_y=(train_y<0).astype('float32')
        model=lgb.train(dict(objective='binary' if binary else objective,num_leaves=7,learning_rate=.04,
            min_data_in_leaf=400,lambda_l2=10,num_threads=4,seed=42,deterministic=True,force_col_wise=True,verbosity=-1),
            lgb.Dataset(train_x,label=train_y,weight=weights),num_boost_round=100)
        test_x=xx[o].reshape(-1,x.shape[-1]);test_z=zz[o].reshape(-1,6)
        costs=np.stack([model.predict(action_features(test_x,test_z,j),num_threads=4) for j in range(6)],-1).reshape(289,273,6)
        raw_costs=costs.copy()
        if binary:costs=.5-costs
        # Baseline is an available zero-cost action. Soft policy uses estimated benefit, not truth masks.
        best=costs.argmin(-1);selected=np.take_along_axis(zz[o],best[...,None],-1)[...,0]
        cutoff=.1 if binary else .001
        hard=np.where(costs.min(-1)<-cutoff,selected,0)
        benefit=np.maximum(-costs-cutoff,0);weights_test=benefit/((.1 if binary else .01)+benefit.sum(-1,keepdims=True))
        soft=(weights_test*zz[o]).sum(-1)
        for mode,delta in [('hard',hard),('soft',soft)]:
            delta[~active]=0;outputs[mode][o]=np.maximum(aa[o]['b']*(1+strength*delta),1)
        (folder/f'gate_{o}.txt').write_text(model.model_to_string(),encoding='utf-8')
        fresh=lgb.Booster(model_str=(folder/f'gate_{o}.txt').read_text(encoding='utf-8'))
        np.testing.assert_array_equal(fresh.predict(action_features(test_x[:100],test_z[:100],0),num_threads=4),raw_costs.reshape(-1,6)[:100,0])
        np.savez_compressed(folder/f'policy_{o}.npz',costs=costs)
        records.append(dict(origin=o,last_label=int(tt.max()),samples=len(train_y),train_cost_range=[float(train_y.min()),float(train_y.max())],reload_exact=True))
        print('BENEFIT19',name,o,records[-1],flush=True)
    for mode,ps in outputs.items():save(name+'_'+mode,ps,aa,strength=strength,objective=objective,mode=mode,records=records,seconds=time.monotonic()-start,source=sha(__file__))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--classify',action='store_true');args=parser.parse_args()
    for strength in [.25,.5]:
        for objective in (['binary','weighted_binary'] if args.classify else ['regression','huber']):run(strength,objective)
