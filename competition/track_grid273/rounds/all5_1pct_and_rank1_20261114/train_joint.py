"""Chronological weekday-only joint-loss residual learner, fixed recipe."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='8'
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.ndimage import uniform_filter1d

P=Path(__file__).resolve().parent
ORIGINS=[625,861,1150,1439,1728]
H,G=289,273
RECIPES={'balanced':[.35,.35,.15,.15],'mask_priority':[.25,.25,.25,.25]}
CONFIG={'seed':1903,'num_leaves':7,'max_depth':3,'learning_rate':.035,'min_data_in_leaf':600,
        'lambda_l2':15,'lambda_l1':.1,'feature_fraction':1.,'bagging_fraction':1.,
        'num_threads':8,'verbosity':-1,'deterministic':True,'force_col_wise':True}

def score(y,p):
    e=abs(y-p)
    return np.array([e.mean(),np.sqrt((e*e).mean())]+[100*(e[m]/y[m]).mean() for m in [y>0,y>=1e4,y>=1e5]])

def feature(o,weekday,ta,native,ex):
    b=(ta[f'{o}_R70'] if f'{o}_R70' in ta else ex[f'r70_{o}']).astype(float)
    hist=weekday[:o-290]
    assert len(hist)==o-290 and len(hist)>=288
    A=np.maximum(b,2000)
    feats=[np.log1p(b)]
    for k in ['q25','q50','q55','q60','q75','mean','b10000','b100000']:
        v=native[f'{k}_{o}'];feats.extend([np.log1p(v),np.clip((v-b)/A,-5,20)])
    for k in ['p1','p10000','p100000']:feats.append(native[f'{k}_{o}'])
    for span in [3,12,36]:
        sm=uniform_filter1d(hist[-288:],size=span,axis=0,mode='wrap')
        v=sm[np.arange(H)%288]
        feats.append(np.clip((v-b)/A,-5,20))
    for a in [np.median(hist,0),np.mean(hist,0),np.std(hist,0),np.quantile(hist,.9,axis=0)]:
        feats.append(np.broadcast_to(np.log1p(a)[None],b.shape))
    for a in [(hist==0).mean(0),(hist>=1e4).mean(0),(hist>=1e5).mean(0)]:
        feats.append(np.broadcast_to(a[None],b.shape))
    t=(np.arange(H)+o-2)%288
    for f in [np.sin(2*np.pi*t/288),np.cos(2*np.pi*t/288),np.sin(4*np.pi*t/288),np.cos(4*np.pi*t/288),np.arange(H)/288]:
        feats.append(np.broadcast_to(f[:,None],b.shape))
    X=np.stack(feats,-1).astype(np.float32)
    assert np.isfinite(X).all()
    return X,b,A

def make_objective(yy,base,A,weights):
    n=yy.size; y=yy.ravel(); b=base.ravel(); a=A.ravel(); w0,w1,w4,w5=weights
    mae=np.mean(abs(y-b)); mse=np.mean((y-b)**2)
    cabs=w0*a/mae
    for threshold,w in [(1e4,w4),(1e5,w5)]:
        m=y>=threshold; metric=np.mean(abs(y[m]-b[m])/y[m])
        cabs[m]+=w*n*a[m]/(m.sum()*y[m]*metric)
    csq=w1*a*a/mse
    smooth=.03
    def objective(pred,data):
        e=pred-data.get_label(); s=np.sqrt(e*e+smooth*smooth)
        grad=cabs*e/s+csq*e
        hess=cabs*smooth*smooth/(s*s*s)+csq
        return grad,hess
    return objective

def main():
    start=time.time(); y=pd.read_csv(P/'inputs/weekday_train.csv').iloc[:,1:].to_numpy(float)
    assert y.shape==(1438,G)
    ta=np.load(P/'inputs/teammate_aligned.npz'); native=np.load(P/'native_mixture.npz'); ex=np.load(P/'inputs/r66_extra_preds.npz')
    # Each constructor receives only the available prefix. No future feature statistics.
    bank={o:feature(o,y[:o-290],ta,native,ex) for o in ORIGINS}
    models=P/'joint_models';models.mkdir(exist_ok=True)
    config={'recipes':RECIPES,'params':CONFIG,'rounds':180,'primary_blend':.25,'residual_bound':'.6*GPU1+10000','truth_min':625,
            'no_blind_window':True,'legacy_prediction_sunday_exposure':True,'new_sunday_labels_read':False}
    (P/'joint_frozen_config.json').write_text(json.dumps(config,indent=2))
    pred={}; prov={}
    for o in ORIGINS[1:]:
        # Prefer the most recent forecast for any target row shared by two origins.
        chosen={}
        for s in ORIGINS:
            if s>=o:break
            for h in range(min(H,o-s)):chosen[s+h]=(s,h)
        idx=sorted(chosen); xs=[]; bs=[]; aa=[]
        for t in idx:
            s,h=chosen[t];X,b,A=bank[s];xs.append(X[h]);bs.append(b[h]);aa.append(A[h])
        X=np.stack(xs).reshape(-1,bank[o][0].shape[-1]);b=np.stack(bs);A=np.stack(aa);yy=y[np.array(idx)-290]
        assert max(idx)<o and min(idx)>=290 and len(idx)==len(set(idx))
        prov[str(o)]={'min_target':min(idx),'max_target':max(idx),'unique_target_rows':len(idx),'features_shape':list(X.shape)}
        target=((yy-b)/A).ravel().astype(np.float32)
        ds=lgb.Dataset(X,label=target,free_raw_data=False)
        for name,weights in RECIPES.items():
            model=lgb.train(dict(CONFIG,objective=make_objective(yy,b,A,weights)),ds,num_boost_round=180)
            model.save_model(str(models/f'{name}_{o}.txt'))
            fu,base,scale=bank[o]
            delta=model.predict(fu.reshape(-1,fu.shape[-1])).reshape(H,G)*scale
            gp=ta[f'{o}_GPU1'].astype(float)
            # Correct the same R70 residual anchor used in training; GPU1 is retained as the blend parent.
            head=np.maximum(base+delta,0)
            correction=np.clip(head-gp,-.6*gp-10000,.6*gp+10000)
            p=np.maximum(gp+.25*correction,0)
            pred[f'{name}_{o}']=p
            pred[f'head_{name}_{o}']=head
        print('trained',o,prov[str(o)],'seconds',round(time.time()-start,1),flush=True)
    np.savez_compressed(P/'joint_predictions.npz',**pred)
    result={'config':config,'provenance':prov,'versions':{'numpy':np.__version__,'lightgbm':lgb.__version__},'candidates':{}}
    for name in RECIPES:
        rs={}
        for o in ORIGINS[1:-1]:
            yy=y[o-290:o-290+H];mb=score(yy,ta[f'{o}_GPU1']);m=score(yy,pred[f'{name}_{o}'])
            rs[str(o)]={'metrics':m.tolist(),'gain_gpu1_pct':(100*(1-m/mb)).tolist()}
        yy=np.concatenate([y[o-290:o-290+H] for o in ORIGINS[1:-1]])
        bb=np.concatenate([ta[f'{o}_GPU1'] for o in ORIGINS[1:-1]])
        pp=np.concatenate([pred[f'{name}_{o}'] for o in ORIGINS[1:-1]])
        m=score(yy,pp);mb=score(yy,bb)
        rs['pooled']={'metrics':m.tolist(),'gain_gpu1_pct':(100*(1-m/mb)).tolist()}
        result['candidates'][name]=rs;print(name,json.dumps(rs),flush=True)
    (P/'joint_result.json').write_text(json.dumps(result,indent=2));print('DONE',flush=True)

if __name__=='__main__':main()
