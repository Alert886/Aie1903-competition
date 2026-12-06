"""Bounded mid-flow repair on frozen Round22 predictions; eight fixed policies."""
from round22_protected import Data,ROOT,ALL,ORIGINS,KEYS,np,pd,write,read,sha,metrics,compare,assess,risk_function,parents,support,conditional,inputs as previous_inputs,strata
from scipy.optimize import minimize
import time

OUT=ROOT.parent/'round23_middle_20261103'
CONFIGS=[dict(name=f'{gate}_{guard}_l2{reg}',gate=gate,guard=guard,reg=reg)
         for gate in ['point','quantiles'] for guard in ['core','all'] for reg in [.002,.02]]

def inputs():
    aa=previous_inputs()
    for o,a in aa.items():
        a['ref16']=a['b'];a['ref18']=np.load(ROOT.parent/f'round18_grid273_20261103/predictions/prediction_{o}.npy')
        a['b']=np.load(ROOT.parent/f'round22_protected_20261103/runs/joint_point_l20.002_w1.0/prediction_{o}.npy')
    return aa

def gate_values(p):
    log=np.log10(np.maximum(p,1));inside=(log>4)&(log<6)
    full=np.where(inside,np.sin(np.pi*(log-4)/2)**2,0)
    lower=full/(1+(p/1e5)**4)
    return lower,full-lower

def basis(a,mode):
    b=a['b']
    if mode=='point':lo,hi=gate_values(b)
    else:
        ll,hh=gate_values(a['q']);lo=ll.mean(0);hi=hh.mean(0)
    band=lo+hi;cap=.02*b
    clip=lambda p:np.clip(p,-cap,cap)
    innovation=lambda p,center:cap*np.clip((np.log1p(p)-np.log1p(center))/.25,-1,1)
    return np.stack([band*clip(a['ref16']-b),band*clip(a['ref18']-a['ref16']),
        lo*innovation(a['masked1e4'],conditional(a['q'],1e4)),hi*innovation(a['masked1e5'],conditional(a['q'],1e5)),
        cap*lo,-cap*lo,cap*hi,-cap*hi],-1)

def mature(d,aa,zz,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);rows.append((d.values[s:s+n],aa[s]['b'][:n],zz[s][:n],np.arange(s,s+n)))
    if not rows:return None
    return dict(zip(['y','b','z','times'],[np.concatenate(v) for v in zip(*rows)]))

def metric_risk(y,b,z,w,indices):
    # Restrict to present metrics: low-flow samples do not define masked errors.
    den=w.sum();assert den>0
    def calc(beta):
        raw=b+z@beta;p=np.maximum(raw,1);e=p-y;sg=np.sign(e)*(raw>1)
        rm=np.sqrt((w*e*e).sum()/den);vals=[];jacs=[]
        for i in indices:
            if i==0:vals.append((w*abs(e)).sum()/den);jacs.append(np.einsum('tc,tck->k',w*sg,z)/den)
            elif i==1:vals.append(rm);jacs.append(np.einsum('tc,tck->k',w*e*(raw>1),z)/den/max(rm,1e-12))
            else:
                mask=y>0 if i==2 else y>=1e4 if i==3 else y>=1e5
                wm=w*mask;assert wm.sum()>0
                v=wm/np.maximum(y,1)/wm.sum();vals.append((v*abs(e)).sum());jacs.append(np.einsum('tc,tck->k',v*sg,z))
        return np.array(vals),np.stack(jacs)
    ref=calc(np.zeros(z.shape[-1]))[0];assert (ref>0).all();cache={}
    def normalized(beta):
        if 'beta' not in cache or not np.array_equal(beta,cache['beta']):
            v,j=calc(beta);cache.update(beta=beta.copy(),value=v/ref,jac=j/ref[:,None])
        return cache['value'],cache['jac']
    return normalized

def fit_group(pack,train,guard,reg):
    y=pack['y'][:,train];b=pack['b'][:,train];z=pack['z'][:,train]
    _,ix,count=np.unique(pack['times'],return_inverse=True,return_counts=True);w=np.broadcast_to(1/count[ix,None],b.shape)
    whole=metric_risk(y,b,z,w,[0,1,2,3,4]);low=metric_risk(y,b,z,w*(y<1e4),[0,2])
    peak=metric_risk(y,b,z,w*(y>=1e6),[0,1])
    mid=[metric_risk(y,b,z,w*((y>=a)&(y<c)),[2]) for a,c in [(1e4,1e5),(1e5,1e6)]]
    def protected(beta):
        pairs=[f(beta) for f in [whole,low,peak]];return np.concatenate([p[0] for p in pairs]),np.concatenate([p[1] for p in pairs])
    limits=np.ones(9)
    if guard=='core':limits[2:5]=1.002
    def fun(beta):
        v,j=whole(beta);pairs=[f(beta) for f in mid]
        return v.mean()+.125*sum(x[0][0] for x in pairs)+reg*np.dot(beta,beta),j.mean(0)+.125*sum(x[1][0] for x in pairs)+2*reg*beta
    cons=[dict(type='ineq',fun=lambda v:1-v.sum(),jac=lambda v:-np.ones(8)),
          dict(type='ineq',fun=lambda v:limits-protected(v)[0],jac=lambda v:-protected(v)[1])]
    result=minimize(fun,np.zeros(8),jac=True,method='SLSQP',bounds=[(0,1)]*8,constraints=cons,
        options=dict(maxiter=150,ftol=1e-10))
    beta=result.x;v,_=protected(beta)
    accepted=bool(result.success and np.isfinite(beta).all() and beta.min()>=-1e-8 and beta.sum()<=1.0000001 and
        (v<=limits+1e-7).all() and fun(beta)[0]<1.25-1e-9)
    if not accepted:beta=np.zeros(8)
    return beta,dict(success=bool(result.success),accepted=accepted,message=str(result.message),ratios=protected(beta)[0].tolist(),
        limits=limits.tolist(),mid_ratios=[float(f(beta)[0][0]) for f in mid],last_label=int(pack['times'].max()))

def predict(a,z,o,parent,coeff):
    b=a['b'];delta=np.zeros_like(b)
    for g in range(5):
        ids=parent%5==g;delta[:,ids]=z[:,ids]@coeff[g]
    delta[~support(o)]=0;scale=min(1.,.002*b.sum()/max(abs(delta.sum()),1e-12))
    return np.maximum(b+scale*delta,1),scale

def score(d,aa,ps):
    main=assess(ps,aa);ref16={o:{'b':a['ref16']} for o,a in aa.items()};c16=assess(ps,ref16)
    sub16=strata(d,ref16,ps);oldsub=strata(d,ref16,{o:a['b'] for o,a in aa.items()});mid={}
    for label,lo,hi in [('lower',1e4,1e5),('upper',1e5,1e6)]:
        scores=[];refs=[]
        for o in ORIGINS:
            y=d.values[o:o+289];mask=(y>=lo)&(y<hi)
            scores.append(metrics(y[mask],ps[o][mask]));refs.append(metrics(y[mask],aa[o]['b'][mask]))
        mid[label]={k:float(100*(1-np.mean([s[k]/r[k] for s,r in zip(scores,refs)]))) for k in ['MAE','RMSE','MAPE']}
    retained=all(sub16['low']['metric_gains'][k]>=.75*oldsub['low']['metric_gains'][k] for k in ['MAE','MAPE'])
    flow_ok=bool(retained and all(sub16['high']['metric_gains'][k]>=-1e-9 for k in ['MAE','RMSE']) and all(m['MAPE']>0 for m in mid.values()))
    return dict(vs_round22=main,vs_round16=c16,vs_round18=compare(main['scores'],[metrics(d.values[o:o+289],aa[o]['ref18']) for o in ORIGINS]),
        strata_vs_round16=sub16,middle_vs_round22=mid,low_gain_retained=bool(retained),flow_target_met=flow_ok,
        promoted=bool(main['qualifies'] and c16['qualifies'] and flow_ok))

def run():
    d=Data();aa=inputs();parent=parents(d);OUT.mkdir(exist_ok=True)
    write(OUT/'protocol.json',dict(configs=CONFIGS,source=sha(__file__),seed=42,data=d.fingerprint,reference='Round22 and Round16',
        exposed_history=True,automatic_submission=False))
    zz={gate:{o:basis(a,gate) for o,a in aa.items()} for gate in ['point','quantiles']};rows=[]
    for cfg in CONFIGS:
        folder=OUT/'runs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():rows.append(read(folder/'result.json'));continue
        start=time.monotonic();ps={};records=[]
        for o,a in aa.items():
            pack=mature(d,aa,zz[cfg['gate']],o);rec=dict(origin=o)
            if pack is None or len(np.unique(pack['times']))<288:
                ps[o]=a['b'].copy();rec['fallback']='fewer_than_288_unique_mature_times'
            else:
                coeff=[];info=[]
                for g in range(5):
                    beta,detail=fit_group(pack,parent%5!=g,cfg['guard'],cfg['reg']);coeff.append(beta);info.append(detail)
                ps[o],scale=predict(a,zz[cfg['gate']][o],o,parent,np.array(coeff))
                rec.update(coefficients=np.array(coeff).tolist(),fits=info,volume_scale=scale)
            assert np.isfinite(ps[o]).all() and ps[o].min()>=0
            np.save(folder/f'prediction_{o}.npy',ps[o]);records.append(rec)
        row=dict(**cfg,records=records,seconds=time.monotonic()-start,**score(d,aa,ps))
        write(folder/'result.json',row);rows.append(row);write(OUT/'screen.json',dict(rows=rows,complete=len(rows)==len(CONFIGS)))
        print('ROUND23',cfg['name'],'R22',row['vs_round22']['comparison'],'R16',row['vs_round16']['comparison']['metric_wins'],
            'mid',row['middle_vs_round22'],'flow',row['flow_target_met'],'promoted',row['promoted'],flush=True)

if __name__=='__main__':run()
