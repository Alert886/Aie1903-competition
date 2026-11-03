"""Preregistered shared-shape denoising and cross-parent calibration, CPU only."""
from round20_robust import Data,ROOT,ALL,ORIGINS,KEYS,np,pd,load,write,read,sha,metrics,compare,assess,risk_function
from round19_projected import project
from round18_centered import support
from scipy.optimize import minimize
import argparse,time,os

OUT=ROOT.parent/'round21_shared_20261103'
CONFIGS=([dict(name=f'peer_k{k}_w{w}',kind='peer',size=k,weight=w) for k in [8,24] for w in [.05,.15]]+
         [dict(name=f'spectral_r{k}_w{w}',kind='spectral',size=k,weight=w) for k in [2,6] for w in [.05,.15]]+
         [dict(name=f'crossparent_c{cap}_w{w}',kind='crossparent',cap=cap,weight=w) for cap in [.025,.05] for w in [.25,1.]])

def parents(d):
    m=pd.read_csv(ROOT/'data/grid273/grid_cell_membership.csv').set_index('grid_id')
    return np.array([int(m.loc[g,'cell_id'].split('_')[1])-1 for g in d.columns])

def standard(d,o):
    h=np.log1p(d.values[max(0,o-576):o]);mu=h.mean(0);sd=np.maximum(h.std(0),.25)
    return (h-mu)/sd,mu,sd

def shape(d,o,b,kind,size,parent):
    h,mu,sd=standard(d,o);q=(np.log1p(b)-mu)/sd
    if kind=='peer':
        h=h[-288:];h=h-h.mean(0);h/=np.maximum(np.sqrt((h*h).sum(0)),1e-12)
        similarity=h.T@h;similarity[parent[:,None]==parent[None,:]]=-np.inf
        ids=np.argsort(-similarity,axis=1,kind='stable')[:,:size]
        weights=np.maximum(np.take_along_axis(similarity,ids,axis=1),0)**2
        weights/=np.maximum(weights.sum(1,keepdims=True),1e-12)
        target=(q[:,ids]*weights[None]).sum(-1)
        target[:,weights.sum(1)==0]=q[:,weights.sum(1)==0]
    else:
        _,_,vt=np.linalg.svd(h,full_matrices=False);v=vt[:size].T
        target=q@v@v.T
    return np.clip((target-q)*sd,-2,2)

def bins(d,o,b):
    scale=np.maximum(d.values[max(0,o-288):o].mean(0),1)
    return np.digitize(b/scale,[.25,.5,1,2,4])

def mature(d,aa,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s)
        rows.append((d.values[s:s+n],aa[s]['b'][:n],bins(d,s,aa[s]['b'])[:n],np.arange(s,s+n)))
    if not rows:return None
    return dict(zip(['y','b','bins','times'],[np.concatenate(v) for v in zip(*rows)]))

def fit_group(pack,train,cap):
    y=pack['y'][:,train];b=pack['b'][:,train];ib=pack['bins'][:,train]
    _,ix,count=np.unique(pack['times'],return_inverse=True,return_counts=True)
    w=np.broadcast_to(1/count[ix,None],b.shape)
    z=cap*b[...,None]*(ib[...,None]==np.arange(6))
    f=risk_function(y,b,z,w)
    def fun(beta):
        r,j=f(beta)
        # Six shared coefficients, strongly shrunk toward unchanged predictions.
        return r.mean()+.02*np.dot(beta,beta),j.mean(0)+.04*beta
    result=minimize(fun,np.zeros(6),jac=True,method='L-BFGS-B',bounds=[(-1,1)]*6,
                    options=dict(maxiter=100,ftol=1e-11,gtol=1e-7))
    beta=result.x
    accepted=bool(result.success and np.isfinite(beta).all() and fun(beta)[0]<1-1e-9)
    if not accepted:beta=np.zeros(6)
    return beta,dict(success=bool(result.success),accepted=accepted,message=str(result.message),training_ratios=f(beta)[0].tolist())

def predict_calibration(d,o,a,parent,cap,weight,coeff):
    ib=bins(d,o,a['b']);b=a['b'];delta=np.zeros_like(b)
    for g in range(5):
        take=parent%5==g;delta[:,take]=cap*b[:,take]*coeff[g][ib[:,take]]*weight
    delta[~support(o)]=0
    scale=min(1.,.002*b.sum()/max(abs(delta.sum()),1e-12))
    return np.maximum(b+scale*delta,0),scale

def run():
    d=Data();aa={o:load(o) for o in ALL};parent=parents(d);OUT.mkdir(exist_ok=True)
    write(OUT/'protocol.json',dict(configs=CONFIGS,seed=42,source=sha(__file__),data=d.fingerprint,
        reference='Round16',exposed_history=True,automatic_submission=False))
    # Reuse a target or fit only when its input/configuration is identical.
    shape_cache={};fit_cache={};rows=[]
    for cfg in CONFIGS:
        folder=OUT/'runs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():rows.append(read(folder/'result.json'));continue
        start=time.monotonic();ps={};records=[]
        for o,a in aa.items():
            b=a['b'];rec=dict(origin=o)
            if cfg['kind']!='crossparent':
                key=(o,cfg['kind'],cfg['size'])
                if key not in shape_cache:shape_cache[key]=shape(d,o,b,cfg['kind'],cfg['size'],parent)
                ps[o]=b+project(b,cfg['weight']*shape_cache[key],.05,0)
            else:
                key=(o,cfg['cap']);pack=mature(d,aa,o)
                if pack is None or len(np.unique(pack['times']))<288:
                    ps[o]=b.copy();rec['fallback']='fewer_than_288_unique_mature_times'
                else:
                    if key not in fit_cache:
                        co=[];info=[]
                        for g in range(5):
                            beta,detail=fit_group(pack,parent%5!=g,cfg['cap']);co.append(beta);info.append(detail)
                        fit_cache[key]=(np.array(co),info)
                    coeff,info=fit_cache[key]
                    ps[o],scale=predict_calibration(d,o,a,parent,cfg['cap'],cfg['weight'],coeff)
                    rec.update(coefficients=coeff.tolist(),fits=info,volume_scale=scale,last_label=int(pack['times'].max()))
            assert np.isfinite(ps[o]).all() and ps[o].min()>=0
            np.save(folder/f'prediction_{o}.npy',ps[o]);records.append(rec)
        row=dict(**cfg,records=records,seconds=time.monotonic()-start,**assess(ps,aa))
        row['vs_round18']=compare(row['scores'],[metrics(d.values[o:o+289],np.load(ROOT.parent/f'round18_grid273_20261103/predictions/prediction_{o}.npy')) for o in ORIGINS])
        write(folder/'result.json',row);rows.append(row)
        write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==len(CONFIGS)))
        print('ROUND21',cfg['name'],row['comparison'],'stable',row['stable'],'qualifies',row['qualifies'],flush=True)

if __name__=='__main__':run()
