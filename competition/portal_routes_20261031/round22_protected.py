"""Small preregistered family: preserve peak risk while correcting low flow."""
from round21_shared import Data,ROOT,ALL,ORIGINS,KEYS,np,pd,load as old_load,write,read,sha,metrics,compare,assess,risk_function,parents
from round18_centered import support,conditional
from scipy.optimize import minimize
import time

OUT=ROOT.parent/'round22_protected_20261103'
CONFIGS=([dict(name=f'low_{risk}_w{w}',kind='low',risk=risk,weight=w) for risk in ['point','upper'] for w in [.25,1.]]+
 [dict(name=f'joint_{risk}_l2{reg}_w{w}',kind='joint',risk=risk,reg=reg,weight=w)
  for risk in ['point','upper'] for reg in [.002,.02] for w in [.25,1.]])

def inputs():
    aa={o:old_load(o) for o in ALL}
    for o,a in aa.items():
        a['mae']=np.load(ROOT.parent/f'round17_specialists_20261103/champions/mae/prediction_{o}.npy')
        a['r21']=np.load(ROOT.parent/f'round21_shared_20261103/runs/crossparent_c0.05_w1.0/prediction_{o}.npy')
    return aa

def history_upper(d,o):
    ix=np.arange(o)%288;result=[]
    for phase in (o+np.arange(288))%288:
        distance=abs(ix-phase);mask=np.minimum(distance,288-distance)<=12
        result.append(np.quantile(d.values[:o][mask],.9,axis=0))
    return np.stack(result+[result[0]])

def risk_level(d,o,a,mode,hist=None):
    if mode=='point':return a['b']
    return np.maximum.reduce([a['b'],a['q'][8],history_upper(d,o) if hist is None else hist])

def protection(risk):
    # Smooth with exact zero above the fixed high-flow threshold.
    return np.maximum(1-(risk/1e5)**2,0)**2

def basis(a,risk):
    b=a['b'];low=1/(1+(risk/1e4)**2);remaining=protection(risk)
    low*=remaining;middle=remaining-low;high=1-remaining
    def direction(p,center):return .025*b*np.clip((np.log1p(p)-np.log1p(center))/.25,-1,1)
    return np.stack([low*direction(a['mape'],b),middle*direction(a['masked1e4'],conditional(a['q'],1e4)),
                     high*direction(a['mae'],b),high*direction(a['rmse'],b)],-1)

def mature(d,aa,zz,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s)
        rows.append((d.values[s:s+n],aa[s]['b'][:n],zz[s][:n],np.arange(s,s+n)))
    if not rows:return None
    return dict(zip(['y','b','z','times'],[np.concatenate(v) for v in zip(*rows)]))

def fit_group(pack,train,reg):
    y=pack['y'][:,train];b=pack['b'][:,train];z=pack['z'][:,train]
    _,ix,count=np.unique(pack['times'],return_inverse=True,return_counts=True)
    w=np.broadcast_to(1/count[ix,None],b.shape)
    whole=risk_function(y,b,z,w);peak=risk_function(y,b,z,w*(y>=1e5))
    def calc(beta):
        v,j=whole(beta);p,k=peak(beta)
        return np.r_[v,p[:2]],np.vstack([j,k[:2]])
    limits=np.array([1,1,1.002,1.002,1.002,1,1])
    def fun(beta):
        r,j=whole(beta);return r.mean()+reg*np.dot(beta,beta),j.mean(0)+2*reg*beta
    cons=[dict(type='ineq',fun=lambda v:1-v.sum(),jac=lambda v:-np.ones(4)),
          dict(type='ineq',fun=lambda v:limits-calc(v)[0],jac=lambda v:-calc(v)[1])]
    result=minimize(fun,np.zeros(4),jac=True,method='SLSQP',bounds=[(0,1)]*4,constraints=cons,
        options=dict(maxiter=120,ftol=1e-10))
    beta=result.x;values,_=calc(beta)
    feasible=bool(np.isfinite(beta).all() and beta.min()>=-1e-8 and beta.sum()<=1.0000001 and (values<=limits+1e-7).all())
    accepted=bool(result.success and feasible and fun(beta)[0]<1-1e-9)
    if not accepted:beta=np.zeros(4)
    return beta,dict(success=bool(result.success),accepted=accepted,message=str(result.message),ratios=calc(beta)[0].tolist(),
        limits=limits.tolist(),last_label=int(pack['times'].max()))

def predict(a,z,o,parent,coeff,weight):
    b=a['b'];delta=np.zeros_like(b)
    for g in range(5):
        take=parent%5==g;delta[:,take]=z[:,take]@coeff[g]*weight
    delta[~support(o)]=0
    scale=min(1.,.002*b.sum()/max(abs(delta.sum()),1e-12))
    return np.maximum(b+scale*delta,1),scale

def strata(d,aa,ps):
    result={}
    for name,lo,hi in [('low',0,1e4),('middle',1e4,1e5),('high',1e5,np.inf)]:
        scores=[];refs=[]
        for o in ORIGINS:
            y=d.values[o:o+289];m=(y>=lo)&(y<hi)
            scores.append(metrics(y[m],ps[o][m]));refs.append(metrics(y[m],aa[o]['b'][m]))
        keys=['MAE','RMSE','MAPE'];ratio={k:float(100*(1-np.mean([s[k]/r[k] for s,r in zip(scores,refs)]))) for k in keys}
        result[name]=dict(metric_gains=ratio,scores=scores,refs=refs)
    return result

def run():
    d=Data();aa=inputs();parent=parents(d);OUT.mkdir(exist_ok=True)
    write(OUT/'protocol.json',dict(configs=CONFIGS,seed=42,source=sha(__file__),data=d.fingerprint,
        reference='Round16',exposed_history=True,automatic_submission=False))
    hist={o:history_upper(d,o) for o in ALL}
    risks={mode:{o:risk_level(d,o,a,mode,hist[o]) for o,a in aa.items()} for mode in ['point','upper']}
    zz={mode:{o:basis(a,risks[mode][o]) for o,a in aa.items()} for mode in risks}
    cache={};rows=[]
    for cfg in CONFIGS:
        folder=OUT/'runs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():rows.append(read(folder/'result.json'));continue
        start=time.monotonic();ps={};records=[]
        for o,a in aa.items():
            rec=dict(origin=o);b=a['b']
            if cfg['kind']=='low':
                delta=(a['r21']-b)*protection(risks[cfg['risk']][o])*cfg['weight']
                scale=min(1.,.002*b.sum()/max(abs(delta.sum()),1e-12));ps[o]=np.maximum(b+scale*delta,1);rec['volume_scale']=scale
            else:
                pack=mature(d,aa,zz[cfg['risk']],o)
                if pack is None or len(np.unique(pack['times']))<288:
                    ps[o]=b.copy();rec['fallback']='fewer_than_288_unique_mature_times'
                else:
                    key=(o,cfg['risk'],cfg['reg'])
                    if key not in cache:
                        co=[];info=[]
                        for g in range(5):
                            beta,detail=fit_group(pack,parent%5!=g,cfg['reg']);co.append(beta);info.append(detail)
                        cache[key]=(np.array(co),info)
                    coeff,info=cache[key];ps[o],scale=predict(a,zz[cfg['risk']][o],o,parent,coeff,cfg['weight'])
                    rec.update(coefficients=coeff.tolist(),fits=info,volume_scale=scale)
            assert ps[o].shape==(289,273) and np.isfinite(ps[o]).all() and ps[o].min()>=0
            np.save(folder/f'prediction_{o}.npy',ps[o]);records.append(rec)
        assessment=assess(ps,aa);sub=strata(d,aa,ps)
        flow_ok=bool(sub['high']['metric_gains']['MAE']>=-1e-9 and sub['high']['metric_gains']['RMSE']>=-1e-9 and sub['low']['metric_gains']['MAPE']>0)
        row=dict(**cfg,records=records,seconds=time.monotonic()-start,**assessment,strata=sub,flow_target_met=flow_ok,
            promoted=bool(assessment['qualifies'] and flow_ok))
        row['vs_round18']=compare(row['scores'],[metrics(d.values[o:o+289],np.load(ROOT.parent/f'round18_grid273_20261103/predictions/prediction_{o}.npy')) for o in ORIGINS])
        write(folder/'result.json',row);rows.append(row);write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==len(CONFIGS)))
        print('ROUND22',cfg['name'],row['comparison'],'high',sub['high']['metric_gains'],'promoted',row['promoted'],flush=True)

if __name__=='__main__':run()
