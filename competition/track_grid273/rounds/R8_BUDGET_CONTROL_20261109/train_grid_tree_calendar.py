"""GPU boosted-tree regime and risk specialists with early Sunday supervision."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def metrics(y,p):
    e=abs(y-p);return np.r_[e.mean(),np.sqrt(np.mean(e*e)),[100*np.mean(e[m]/y[m]) for m in (y>0,y>=10000,y>=100000)]]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--gridroot',type=Path,required=True);a=ap.parse_args()
    out=a.root/'tree_calendar_training';out.mkdir(exist_ok=True);sys.path.insert(0,str(a.gridroot/'input'))
    import grid273_sunday_coverage_gpu as coverage
    coverage.ANCHOR='mean'
    data=a.gridroot/'input/data';frame=pd.read_csv(data/'grid_train.csv');truth=frame.iloc[:,1:].to_numpy(float)
    membership=pd.read_csv(data/'grid_cell_membership.csv').set_index('grid_id');parent,_=pd.factorize(membership.loc[frame.columns[1:],'cell_id'])
    dates=pd.date_range(frame.timestamp.iloc[0],periods=2017,freq='5min')
    def calendarize(x,origin):
        stamps=dates[origin:origin+289];weekend=(stamps.dayofweek.to_numpy()>=5).astype('f4')
        shape=(289,273)
        extras=np.stack([np.broadcast_to(weekend[:,None],shape),np.broadcast_to(parent/29,shape),np.broadcast_to(np.arange(273)/272,shape)],-1).astype('f4')
        return np.concatenate([x,extras],-1)
    cache=out/'features';cache.mkdir(exist_ok=True)
    old=[a.gridroot/f'grid_coverage_mean_{part}_20261107/features' for part in ('dev','retrospective','final')]
    def features(origin):
        digest=hashlib.sha256(np.ascontiguousarray(truth[:origin]).tobytes()).hexdigest()
        for folder in old+[cache]:
            p=folder/f'{origin}.npz'
            if p.exists():
                with np.load(p,allow_pickle=False) as z:
                    assert str(z['prefix_sha'])==digest
                    return calendarize(z['x'],origin)
        x,anchor=coverage.features(truth,parent,origin)
        np.savez_compressed(cache/f'{origin}.npz',x=x,anchor=anchor,prefix_sha=digest)
        return calendarize(x,origin)
    plan=dict(source_sha256=sha(Path(__file__)),feature_source_sha256=sha(a.gridroot/'input/grid273_sunday_coverage_gpu.py'),
              data_sha256=sha(data/'grid_train.csv'),xgboost=xgb.__version__,first_origin=48,label_stride=3,origin_stride=48,
              origins=[861,1150,1439,1728],methods=['regime','mape_quantile','raw_squared','mask10k','mask100k'],
              device='cuda',steps=300,history_previously_explored=True,official_result=None,
              extra_features=['future_weekend','parent_id','grid_id'],sunday_label_weight=4.)
    write(out/'PLAN.json',plan);records=[]
    for origin in plan['origins']:
        starts=list(range(48,origin-47,48));multiplicity=np.zeros(origin);selected=[]
        for i,s in enumerate(starts):
            n=min(289,origin-s);lead=np.unique(np.r_[np.arange(i%3,n,3),n-1]);t=s+lead
            multiplicity[t]+=1;selected.append((s,lead,t))
        xx=[];yy=[];ww=[]
        for s,lead,t in selected:
            x=features(s)[lead];xx.append(x.reshape(-1,x.shape[-1]));yy.append(truth[t].ravel())
            sunday=(dates[t].dayofweek.to_numpy()==6)
            w=np.exp((t-origin)/1152)/multiplicity[t]*np.where(sunday,4.,1.);ww.append(np.repeat(w,273))
        x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww);w/=w.mean();future=features(origin)
        corrupted=truth.copy();corrupted[origin:]=1e12;check,_=coverage.features(corrupted,parent,origin)
        np.testing.assert_array_equal(future,calendarize(check,origin))
        xf=future.reshape(-1,future.shape[-1]);outputs={};rundata=[]
        for method in plan['methods']:
            folder=out/f'{origin}/{method}';folder.mkdir(parents=True,exist_ok=False)
            params=dict(device='cuda',tree_method='hist',max_depth=5,eta=.04,min_child_weight=30,reg_lambda=15,
                        subsample=.85,colsample_bytree=.9,seed=2732026,nthread=4,max_bin=128)
            mask=np.ones(len(y),bool);weight=w.copy()
            if method=='regime':
                target=np.digitize(y,[0,1,10,100,1000,10000,100000,1000000],right=True)
                params.update(objective='multi:softprob',num_class=9)
            elif method=='raw_squared':target=y/1e6;params['objective']='reg:squarederror'
            else:
                threshold={'mape_quantile':0,'mask10k':10000,'mask100k':100000}[method]
                mask=y>0 if threshold==0 else y>=threshold
                target=np.log1p(y);weight=w/np.maximum(y,1);weight/=weight[mask].mean()
                params.update(objective='reg:quantileerror',quantile_alpha=[.3,.5,.7] if method=='mape_quantile' else [.5])
            started=time.perf_counter();train=xgb.QuantileDMatrix(x[mask],label=target[mask],weight=weight[mask],max_bin=128)
            model=xgb.train(params,train,num_boost_round=300,verbose_eval=False)
            config=json.loads(model.save_config());assert config['learner']['generic_param']['device']=='cuda:0'
            path=folder/'model.ubj';model.save_model(path);pred=model.predict(xgb.DMatrix(xf))
            loaded=xgb.Booster();loaded.load_model(path);loaded.set_param({'device':'cuda'})
            replay=loaded.predict(xgb.DMatrix(xf));np.testing.assert_allclose(pred,replay,rtol=1e-4,atol=1e-5)
            if method=='regime':pred=pred.reshape(289,273,9)
            elif method=='raw_squared':pred=np.maximum(pred.reshape(289,273)*1e6,1)
            elif method=='mape_quantile':pred=np.maximum(np.expm1(np.clip(pred,0,25)),1).reshape(289,273,3)
            else:pred=np.maximum(np.expm1(np.clip(pred.reshape(289,273),0,25)),1)
            outputs[method]=pred;np.save(folder/'prediction.npy',pred)
            record=dict(origin=origin,method=method,rows=int(mask.sum()),max_training_label=int(max(t.max() for _,_,t in selected)),
                        gpu_device=config['learner']['generic_param']['device'],future_features_equal=True,reloaded_predictions_close=True,
                        reload_max_difference=float(abs(replay-model.predict(xgb.DMatrix(xf))).max()),
                        source_sha256=sha(Path(__file__)),model_sha256=sha(path),prediction_sha256=sha(folder/'prediction.npy'),seconds=time.perf_counter()-started)
            assert record['max_training_label']<origin
            write(folder/'complete.json',record);records.append(record);print('GRID_TREE_TRAINED',json.dumps(record),flush=True)
        np.savez_compressed(out/f'outputs_{origin}.npz',**outputs)
    write(out/'TRAINING_MANIFEST.json',dict(plan=plan,runs=records,completed_gpu_runs=len(records),official_result=None))
    print('GRID_TREE_COMPLETE',flush=True)
if __name__=='__main__':main()
