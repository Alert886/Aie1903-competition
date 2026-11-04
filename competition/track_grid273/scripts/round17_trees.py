"""Loss-exact weighted residual trees, trained only on matured OOF rows."""
from round17_specialists import *
import lightgbm as lgb

def features(d,o):
    a=load(o);b=a['b'];v=d.values[:o];shape=b.shape;tile=lambda v:np.broadcast_to(v,shape)
    x=[np.log1p(b)/14,np.log1p(a['m_best'])/14]
    x += [np.log1p(a['q'][i])/14 for i in [0,2,4,6,8]]
    for n in [12,72,288,o]:
        h=v[-n:];positive=h>0;count=positive.sum(0).clip(1)
        inverse=np.where(positive,1/np.maximum(h,1),0).sum(0)/count
        x += [tile(np.log1p(h.mean(0))/14),tile((h==0).mean(0)),
              tile(np.log1p(1/np.maximum(inverse,1e-12))/14),tile(((h>0)&(h<1e4)).sum(0)/count),
              tile(((h>0)&(h<1e5)).sum(0)/count)]
    x += [tile(d.clock[o:o+289,i,None]) for i in range(2)]+[tile(np.arange(289)[:,None]/288)]
    return np.stack(x,-1).astype('float32')

def run(task,leaves):
    d=Data();xx={o:features(d,o) for o in ALL};floor=FLOORS[task];key=KEY[task]
    bases={o:np.maximum(load(o)['m_best' if task=='mape' else 'b'],floor) for o in ALL}
    folder=OUT/'trees'/f'{task}_leaves{leaves}';folder.mkdir(parents=True,exist_ok=True);ps={};records=[]
    params=dict(objective='regression' if task=='rmse' else 'regression_l1',num_leaves=leaves,max_depth=-1,
        min_data_in_leaf=400,learning_rate=.03,lambda_l2=10,verbosity=-1,num_threads=4,seed=42,
        deterministic=True,force_col_wise=True,boost_from_average=False,feature_fraction=1.)
    for o in ALL:
        rows=[]
        for s in ORIGINS:
            if s>=o:continue
            n=min(289,o-s);t=np.arange(s,s+n);take=t>=o-1152
            rows.append((xx[s][:n][take],bases[s][:n][take],d.values[s:s+n][take],t[take]))
        if not rows:ps[o]=bases[o];continue
        x,b,y,t=[np.concatenate(v) for v in zip(*rows)]
        _,ix,c=np.unique(t,return_inverse=True,return_counts=True);tw=np.broadcast_to((1/c[ix])[:,None],y.shape)
        unique=np.unique(t);cut=unique[-max(24,len(unique)//3)];training=t<cut;validation=~training
        scale=np.maximum(b,1e4);target=(y-b)/scale
        if task=='mae':w=tw*scale
        elif task=='rmse':w=tw*scale**2
        else:
            mask=y>0 if task=='mape' else y>=floor;w=tw*scale/np.maximum(y,1)*mask
        def fit(mask,steps):
            weights=w[mask].ravel();valid=weights>0;weights=weights[valid];weights/=weights.mean()
            data=lgb.Dataset(x[mask].reshape(-1,x.shape[-1])[valid],label=target[mask].ravel()[valid],weight=weights,free_raw_data=True)
            return lgb.train(params,data,num_boost_round=steps)
        m=fit(training,192);choices=[]
        for steps in [32,96,192]:
            pred=np.maximum(b[validation]+scale[validation]*m.predict(x[validation].reshape(-1,x.shape[-1]),num_iteration=steps).reshape(b[validation].shape),floor)
            choices.append(dict(steps=steps,score=metrics(y[validation],pred)[key]))
        chosen=min(choices,key=lambda a:a['score']);reference=metrics(y[validation],b[validation])[key]
        m=fit(np.ones(len(t),bool),chosen['steps']);scale_new=np.maximum(bases[o],1e4)
        pred=np.maximum(bases[o]+scale_new*m.predict(xx[o].reshape(-1,x.shape[-1])).reshape(bases[o].shape),floor)
        seen=np.unique(t%288);supported=np.isin((o+np.arange(289))%288,seen);pred[~supported]=bases[o][~supported]
        model_path=folder/f'model_{o}.txt';model_path.write_text(m.model_to_string(),encoding='utf-8')
        fresh=lgb.Booster(model_str=model_path.read_text(encoding='utf-8'))
        np.testing.assert_array_equal(m.predict(xx[o].reshape(-1,x.shape[-1])),fresh.predict(xx[o].reshape(-1,x.shape[-1])))
        ps[o]=pred;records.append(dict(origin=o,last_label=int(t.max()),inner_cut=int(cut),chosen=chosen,reference=reference,choices=choices,reload_exact=True))
        print('TREES17',task,leaves,o,chosen,flush=True)
    for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
    result=dict(task=task,leaves=leaves,params=params,records=records,version=lgb.__version__,source=sha(__file__),**assess(ps))
    write(folder/'result.json',result);csv(d,ps[1728],OUT/'submissions'/f'grid273_R17_TREE_{task}_{leaves}.csv')
    print('TREE_COMPLETE',task,leaves,result['mean_metrics'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=TASKS[:5],required=True);p.add_argument('--leaves',type=int,default=7);a=p.parse_args();run(a.task,a.leaves)
