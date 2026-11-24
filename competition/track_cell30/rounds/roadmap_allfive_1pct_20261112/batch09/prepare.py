"""Add only known-prefix state/error assimilation to the fixed residual recipe."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch05'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch07'))
import train_risk as t
import visible_training as visible
from common import *
import pandas as pd
import lightgbm as lgb

OUT=Path(__file__).resolve().parent

def state_features(o,frame):
    native=t.features(o,frame)['native21'];p=t.load_base(o);scale=np.maximum(p,5e4)
    n=o-290;history=frame.iloc[:n].to_numpy(float)
    assert len(history)==n and n>0
    clocks=np.arange(n)%288;future=(n+np.arange(289))%288
    global_med=np.median(history,axis=0);global_iqr=np.quantile(history,.75,axis=0)-np.quantile(history,.25,axis=0)
    med=[];spread=[];coverage=[]
    for clock in future:
        d=abs(clocks-clock);rows=history[np.minimum(d,288-d)<=6]
        med.append(np.median(rows,axis=0) if len(rows) else global_med)
        spread.append(np.quantile(rows,.75,axis=0)-np.quantile(rows,.25,axis=0) if len(rows) else global_iqr)
        coverage.append(min(len(rows)/39,1.))
    med=np.asarray(med);spread=np.asarray(spread)
    lag=history[n-288+np.arange(289)%288] if n>=288 else np.broadcast_to(global_med,p.shape)
    short=history[-min(12,n):].mean(0);day=history[-min(288,n):].mean(0)
    momentum=np.log(np.maximum(short,1)/np.maximum(day,1));net=float(np.log(max(float(short.mean()),1)/max(float(day.mean()),1)))
    decay=np.exp(-np.arange(289)[:,None]/72.);slow=np.exp(-np.arange(289)[:,None]/288.)
    prior=[s for s in (336,625,861,1150,1439) if s<o]
    mean_err=median_err=recent_err=std_err=np.zeros(30);available=0.
    if prior:
        s=max(prior);end=min(o,s+289);old=t.load_base(s)[:end-s]
        observed=frame.iloc[s-290:end-290].to_numpy(float)
        assert len(observed)==len(old) and end<=o
        error=(observed-old)/np.maximum(old,5e4)
        mean_err=np.mean(error,axis=0);median_err=np.median(error,axis=0);recent_err=np.mean(error[-min(12,len(error)):],axis=0);std_err=np.std(error,axis=0);available=1.
    block=[np.log(np.maximum(lag,1)/np.maximum(p,1)),np.log(np.maximum(med,1)/np.maximum(p,1)),spread/scale,
           np.broadcast_to(momentum*decay,p.shape),np.broadcast_to(net*decay,p.shape),np.broadcast_to(np.array(coverage)[:,None],p.shape),
           np.broadcast_to(mean_err*slow,p.shape),np.broadcast_to(median_err*slow,p.shape),np.broadcast_to(recent_err*decay,p.shape),
           np.broadcast_to(std_err*slow,p.shape),np.full_like(p,available),np.full_like(p,min(n/288.,3.)/3.)]
    out=np.concatenate([native,np.stack(block,axis=-1)],axis=-1)
    assert out.shape==(289,30,44) and np.isfinite(out).all()
    return np.clip(out,-30,30).astype(np.float32)

def teachers(o,frame):
    groups=visible.visible_rows(o);xx=[];yy=[];pp=[]
    for s,rows in groups.items():
        xx.append(state_features(s,frame)[rows].reshape(-1,44));yy.append(t.truth(s,frame)[rows].ravel());pp.append(t.load_base(s)[rows].ravel())
    x=np.concatenate(xx);y=np.concatenate(yy);p=np.concatenate(pp);residual=(y-p)/1e6
    cap=float(np.clip(np.quantile(abs(y-p)/np.maximum(p,1),.75),.02,.15));base=t.load_base(o);now=state_features(o,frame).reshape(-1,44);heads=[]
    for name,objective,weight in [('mae','regression_l1',np.ones(len(y))),('rmse','regression',np.ones(len(y))),
        ('mape','regression_l1',1/y),('m3','regression_l1',(y>=3e5)/y),('m1','regression_l1',(y>=1e6)/y)]:
        keep=weight>0;weight=weight[keep]/weight[keep].mean()
        model=lgb.train({'objective':objective,'learning_rate':.04,'num_leaves':7,'max_depth':3,'min_data_in_leaf':256,
            'lambda_l2':20.,'seed':1903,'deterministic':True,'force_col_wise':True,'num_threads':4,'verbosity':-1},
            lgb.Dataset(x[keep],label=residual[keep],weight=weight),num_boost_round=60)
        delta=model.predict(now,num_threads=4).reshape(289,30)*1e6;heads.append(np.clip(delta,-cap*base,cap*base))
        folder=OUT/'trained'/str(o);folder.mkdir(parents=True,exist_ok=True);(folder/(name+'.txt')).write_text(model.model_to_string(),encoding='utf-8')
    return np.stack(heads,-1),{'origin':o,'unique_target_times':sum(map(len,groups.values())),'max_training_label':max(s+max(h) for s,h in groups.items()),
         'state_max_raw_observation':o-1,'feature_count':44,'cap_fraction':cap,'training_points':len(y),'new_sunday_access':False}

def gated(p,heads):
    low=1-1/(1+np.exp(-np.log(p/3e5)/.35));high=1/(1+np.exp(-np.log(p/1e6)/.35));g=np.stack([low,1-low-high,high],-1)
    assert g.min()>=-1e-14;np.testing.assert_allclose(g.sum(-1),1.,atol=1e-14)
    return (heads[...,None]*g[...,None,:]).reshape(289,30,15)

def main():
    path=OUT/'fit_inputs.npz'
    if path.exists():raise FileExistsError(path)
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    packed={};heads={};meta={}
    for o in t.FIT:
        d,meta[str(o)]=teachers(o,frame);p=t.load_base(o)
        packed.update({f'{o}_p':p,f'{o}_y':t.truth(o,frame),f'{o}_d':gated(p,d)});heads[str(o)]=d
        print('Prefix state teacher completed',o,meta[str(o)],flush=True)
    np.savez_compressed(path,**packed);np.savez_compressed(OUT/'fit_heads.npz',**heads);write(OUT/'teacher_metadata.json',meta)

if __name__=='__main__':main()
