"""Small, prefix-only classical alternatives. No pretrained inputs or future labels."""
import os,sys,time,argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor

OUT=RUN/'fusion_routes'
METHODS=['seasonal_naive','seasonal_geometric','seasonal_arithmetic','seasonal_recent',
         'seasonal_smooth13','seasonal_level','seasonal_daytrend','seasonal_shock',
         'ridge1','ridge100','ridge1000','linear','extra_trees','random_forest',
         'retrieval1','retrieval8','retrieval32']

def examples(values,o):
    # Only complete, matured 289-step labels are admitted.
    raw=np.array(values[:o],dtype='float64',order='C',copy=True);z=np.log1p(raw);mu=z.mean(0);sd=np.maximum(z.std(0),.1)
    origins=list(range(288,o-288,12));assert origins and max(origins)+289<=o
    def feature(s):
        a=(z[s-144:s]-mu)/sd
        blocks=a.reshape(24,6,-1).mean(1).T
        phase=2*np.pi*(s%288)/288
        return np.c_[blocks,a[-12:].mean(0),a.mean(0),a.std(0),np.full(len(mu),np.sin(phase)),np.full(len(mu),np.cos(phase))]
    xs=[];ys=[]
    for s in origins:
        b=np.log1p(seasonal(raw,s))
        xs.append(feature(s));ys.append(((z[s:s+289]-b)/sd).T)
    x=np.concatenate(xs);y=np.concatenate(ys);query=feature(o)
    return x,y,query,np.log1p(seasonal(raw,o)),sd,origins

def predict(values,o,methods=METHODS):
    raw=np.array(values[:o],dtype='float64',order='C',copy=True);z=np.log1p(raw);ans={}
    for kind in ['naive','geometric','arithmetic']:ans['seasonal_'+kind]=seasonal(raw,o,kind)
    base=ans['seasonal_geometric'];lb=np.log1p(base);phase=(o+np.arange(289))%288
    rec=[]
    for h in range(289):
        ix=np.arange(o+h-288,-1,-288);ix=ix[ix<o]
        w=.5**np.arange(len(ix));rec.append(np.expm1(np.average(z[ix],axis=0,weights=w)))
    ans['seasonal_recent']=np.array(rec)
    ans['seasonal_smooth13']=np.expm1(np.maximum(uniform_filter1d(lb,size=13,axis=0,mode='nearest'),0))
    recent=np.clip((z[-24:]-z[-312:-288]).mean(0),-.5,.5)
    ans['seasonal_level']=np.expm1(np.maximum(lb+.5*recent,0))
    ans['seasonal_shock']=np.expm1(np.maximum(lb+recent*np.exp(-np.arange(289)[:,None]/72),0))
    shift=np.clip(z[-288:].mean(0)-z[-576:-288].mean(0),-.5,.5)
    ans['seasonal_daytrend']=np.expm1(np.maximum(lb+.5*shift,0))
    if any(m not in ans for m in methods):
        x,y,q,b,sd,origins=examples(raw,o)
        for name,alpha in [('linear',0.001),('ridge1',1),('ridge100',100),('ridge1000',1000)]:
            if name in methods:
                model=Ridge(alpha=alpha).fit(x,y);ans[name]=np.expm1(np.clip(b+model.predict(q).T*sd,0,23))
        for name,cls in [('extra_trees',ExtraTreesRegressor),('random_forest',RandomForestRegressor)]:
            if name in methods:
                # Shared model across series, 25 horizon knots; no per-series fit on tiny data.
                hs=np.r_[np.arange(0,288,12),288]
                model=cls(n_estimators=48,max_depth=8,min_samples_leaf=12,max_features=.8,random_state=42,n_jobs=4)
                model.fit(x,y[:,hs]);model.n_jobs=1;knots=model.predict(q)
                residual=np.stack([np.interp(np.arange(289),hs,a) for a in knots]).T
                ans[name]=np.expm1(np.clip(b+residual*sd,0,23))
        # Phase-aware normalized history retrieval across series and complete historical paths.
        feature_sd=np.maximum(x.std(0),.1);xx=x/feature_sd;qq=q/feature_sd
        distance=((qq[:,None]-xx[None])**2).mean(-1);ids=distance.argsort(axis=1,kind='stable')
        for k in [1,8,32]:
            name=f'retrieval{k}'
            if name in methods:
                ix=ids[:,:min(k,len(x))];w=1/(np.take_along_axis(distance,ix,axis=1)+.1);w/=w.sum(1,keepdims=True)
                residual=(y[ix]*w[...,None]).sum(1).T
                ans[name]=np.expm1(np.clip(b+residual*sd,0,23))
    return {k:ans[k] for k in methods}

def run(origins=DEV):
    d=Data();records=[]
    for o in origins:
        pending=[n for n in METHODS if not (OUT/'cpu'/n/f'{o}.npy').exists()]
        if not pending:continue
        start=time.time();ps=predict(d.values,o,pending)
        for n,p in ps.items():
            assert p.shape==(289,CELLS) and np.isfinite(p).all() and (p>=0).all(),(n,p.shape,float(p.min()))
            target=OUT/'cpu'/n/f'{o}.npy';target.parent.mkdir(parents=True,exist_ok=True);np.save(target,p)
        records.append(dict(origin=o,methods=pending,seconds=time.time()-start))
        print('CPU_ROUTES',TRACK,o,len(pending),time.time()-start,flush=True)
    # A deliberately corrupted future must not change any classical prediction.
    poison=d.values.copy();poison[DEV[0]:]=np.nan
    a=predict(d.values,DEV[0]);b=predict(poison,DEV[0])
    errors={}
    for n in METHODS:
        np.testing.assert_allclose(a[n],b[n],rtol=1e-12,atol=1e-8,err_msg=n)
        errors[n]=float(abs(a[n]-b[n]).max())
    np.testing.assert_array_equal(a['seasonal_geometric'][0],a['seasonal_geometric'][288])
    write(OUT/'cpu_checks.json',dict(data=d.fingerprint,source=sha(__file__),future_poison_allclose=True,rtol=1e-12,atol=1e-8,max_abs_difference=errors,lag289=True,methods=METHODS,records=records))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--origins',type=int,nargs='+',default=DEV);a=p.parse_args();run(a.origins)
