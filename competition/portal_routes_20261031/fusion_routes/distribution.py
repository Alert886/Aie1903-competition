"""Native-quantile decisions, matured RACE/PIT, bagging and GPD tail replay.

Inputs are real native quantiles, not a distribution fabricated around point
forecasts. Missing native dependencies are reported as pending.
"""
import sys,os,itertools,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import suite as s
from suite import np,ROOT,RUN,OUT,TRACK,CELLS,THRESHOLDS,DEV,Data,read,write,sha
from scipy.optimize import minimize
from scipy.stats import genpareto
from scipy.spatial.distance import cdist

def native(paths,o):
    p=ROOT/paths[str(o)];a=np.load(p,allow_pickle=False).astype(float)
    assert a.shape==(9,289,CELLS) and np.isfinite(a).all(),(p,a.shape)
    return np.sort(np.maximum(a,0),axis=0)

def inverse(q,u):
    # q[9,H], u[samples,H], output same shape as u.
    z=np.clip((u-.1)*10,0,8);lo=np.minimum(z.astype(int),7);f=z-lo;h=np.arange(q.shape[1])[None]
    return q[lo,h]*(1-f)+q[lo+1,h]*f

def pit(q,y):
    less=(q<y[None]).sum(0);equal=(q==y[None]).sum(0);lo=np.clip(less-1,0,7)
    a=np.take_along_axis(q,lo[None],axis=0)[0];b=np.take_along_axis(q,(lo+1)[None],axis=0)[0]
    delta=np.divide(y-a,b-a,out=np.zeros_like(y),where=b>a);u=.1*(lo+1)+.1*delta
    u=np.where(less==0,.1,np.where(less==9,.9,u));u=np.where(equal>0,.1*(less+1+(equal-1)/2),u)
    return np.clip(u,.1,.9)

def point(values,weights,mape=False):
    w=np.broadcast_to(weights,values.shape).copy()
    if mape:w=np.divide(w,values,out=np.zeros_like(w),where=values>0)
    order=np.argsort(values,axis=0,kind='stable');v=np.take_along_axis(values,order,axis=0);w=np.take_along_axis(w,order,axis=0)
    cum=w.cumsum(0);ix=np.argmax(cum>=.5*cum[-1],axis=0)
    return v[ix,np.arange(v.shape[1])]

def decisions(q):
    pos=(np.linspace(.1,.9,81)-.1)*10;lo=np.minimum(pos.astype(int),7);f=pos-lo
    a=q[lo]*(1-f[:,None,None])+q[lo+1]*f[:,None,None];w=np.r_[.5,np.ones(79),.5]/80
    q25=(q[1]+q[2])/2;q75=(q[6]+q[7])/2;iqr=q75-q25
    result={'central_mean':(a*w[:,None,None]).sum(0),'median':q[4],'q35':.5*(q[2]+q[3]),'q40':q[3],'q45':.5*(q[3]+q[4])}
    for mode in ['local','constant']:
        delta=np.maximum(.5*iqr,1) if mode=='local' else np.maximum(.5*np.median(iqr/(q[4]+1))*q[4],1)
        low=a[0].copy();high=a[-1].copy()
        for _ in range(48):
            mid=(low+high)/2;grad=(np.clip(mid-a,-delta,delta)*w[:,None,None]).sum(0)
            low=np.where(grad<0,mid,low);high=np.where(grad>=0,mid,high)
        score=(np.clip(q[4]-a,-delta,delta)*w[:,None,None]).sum(0)
        result['huber_'+mode]=np.where(abs(score)<=1e-13*np.maximum(delta,1),q[4],(low+high)/2)
    for mode in ['median','mape']:
        result['central_'+mode]=np.stack([point(a[:,:,c],w[:,None],mode=='mape') for c in range(CELLS)],axis=1)
    return result

def descriptor(history,q):
    mu=history.mean(0);sd=np.maximum(history.std(0),1);ctx=((history-mu)/sd).T
    return np.c_[ctx/np.sqrt(len(history)),((q-mu)/sd).T/np.sqrt(289)],ctx/np.sqrt(len(history)),np.maximum(mu,1)

def multiplicity(event):
    w=np.empty(event.shape)
    for h in range(event.shape[1]):
        _,ix,count=np.unique(event[:,h],return_inverse=True,return_counts=True);w[:,h]=1/count[ix]
    return w/w.sum(0)

def retrieval(values,o,paths,q):
    memories=sorted(int(k) for k in paths if int(k)>=256 and int(k)+289<=o)
    if not memories:return {},dict(pending='No fully matured native quantile origin'),None
    desc,ctx,scale=descriptor(values[o-256:o],q[4]);ds=[];cs=[];rs=[];us=[];events=[];origins=[];cells=[]
    for m in memories:
        qm=native(paths,m);dm,cm,sm=descriptor(values[m-256:m],qm[4]);ds.append(dm);cs.append(cm)
        rs.append(((values[m:m+289]-qm[4])/sm).T);us.append(pit(qm,values[m:m+289]).T)
        origins.extend([m]*CELLS);cells.extend(range(CELLS))
    ds=np.concatenate(ds);cs=np.concatenate(cs);rs=np.concatenate(rs);us=np.concatenate(us);origins=np.array(origins);cells=np.array(cells)
    distance=cdist(desc,ds,'sqeuclidean');ids=np.argsort(distance,axis=1,kind='stable')[:,:min(60,len(ds))]
    ctxids=np.argsort(cdist(ctx,cs,'sqeuclidean'),axis=1,kind='stable')[:,:min(60,len(ds))]
    permutation=np.random.default_rng(42+o).permutation(len(ds));result={}
    def robust(rows):
        center=rows.mean(0);dep=(rows-center).mean(1);var=(rows-center-dep[:,None]).std(1)
        def z(v):
            spread=1.4826*np.median(abs(v-np.median(v)));spread=spread if spread>1e-12 else v.std()
            return (v-np.median(v))/spread if spread>1e-12 else np.zeros_like(v)
        anomaly=np.maximum(abs(z(dep)),np.maximum(z(var),0));keep=anomaly<=2.5
        if keep.sum()<(len(rows)+1)//2:
            keep[:]=False;keep[np.argsort(anomaly,kind='stable')[:(len(rows)+1)//2]]=True
        return keep
    for method in ['joint_clock_consensus','context_clock_consensus','joint_clock_mean','shuffled_clock_consensus','global_clock_mean','joint_h_consensus']:
        out=q[4].copy()
        for c in range(CELLS):
            chosen=np.arange(len(ds)) if method=='global_clock_mean' else ctxids[c] if method=='context_clock_consensus' else ids[c]
            if method=='shuffled_clock_consensus':chosen=permutation[chosen]
            ix=np.broadcast_to(np.arange(289),(len(chosen),289)) if method=='joint_h_consensus' else (o-origins[chosen,None]+np.arange(289))%288
            aligned=np.take_along_axis(rs[chosen],ix,axis=1);keep=np.ones(len(chosen),bool) if method.endswith('_mean') else robust(aligned)
            out[:,c]+=np.clip(scale[c]*aligned[keep].mean(0),-.5*q[4,:,c],.5*q[4,:,c])
        result['race_'+method]=out
    # Prior-calibrated differences cancel the chosen finite central decision itself.
    pitresult={};priorresult={};prior=np.linspace(.1,.9,99)
    for mode in ['local','global','shuffled','bagged']:
        for decision in ['median','mape']:pitresult[mode+'_'+decision]=np.empty((289,CELLS))
    for c in range(CELLS):
        pv=inverse(q[:,:,c],np.broadcast_to(prior[:,None],(99,289)));pw=np.full_like(pv,1/99)
        for decision in ['median','mape']:
            priorresult.setdefault(decision,np.empty((289,CELLS)))[:,c]=point(pv,pw,decision=='mape')
        for mode in ['local','global','shuffled','bagged']:
            chosen=np.arange(len(ds)) if mode=='global' else permutation[ids[c]] if mode=='shuffled' else ids[c]
            ix=(o-origins[chosen,None]+np.arange(289))%288
            uu=np.take_along_axis(us[chosen],ix,axis=1);ev=(origins[chosen,None]+ix)*CELLS+cells[chosen,None]
            mapped=inverse(q[:,:,c],uu);weights=multiplicity(ev)
            groups=[np.ones(len(chosen),bool)] if mode!='bagged' else [cells[chosen]%5!=k for k in range(5)]
            bag={decision:[] for decision in ['median','mape']}
            for mask in groups:
                if not mask.any():continue
                ww=weights[mask];ww/=ww.sum(0);samples=np.r_[pv,mapped[mask]];mass=np.r_[.5*pw,.5*ww]
                for decision in bag:bag[decision].append(point(samples,mass,decision=='mape'))
            for decision in bag:pitresult[mode+'_'+decision][:,c]=np.mean(bag[decision],axis=0)
    return result,dict(memory_origins=memories,neighbors=ids.shape[1],last_mature_label=max(memories)+288,query_origin=o,
                       bagging='leave one fixed cell-ID modulo5 stratum out; adapted sparse native library'),(pitresult,priorresult)

def tail(values,o,paths,q):
    records={}
    for m in sorted(int(k) for k in paths if int(k)<o):
        qm=native(paths,m)
        for h in range(min(289,o-m)):records[m+h]=(qm[:,h],values[m+h])
    z=[];times=[];cells=[]
    for t,(qm,y) in records.items():
        width=np.maximum.reduce([qm[8]-qm[7],.01*qm[4],np.ones(CELLS)]);mask=y>qm[8]
        z.extend(((y-qm[8])/width)[mask]);times.extend([t]*mask.sum());cells.extend(np.flatnonzero(mask))
    enough=len(z)>=200 and len(set(times))>=48 and len(set(cells))>=min(50,max(5,CELLS//2))
    excess=0.;meta=dict(excesses=len(z),distinct_times=len(set(times)),distinct_cells=len(set(cells)),fallback=not enough)
    if enough:
        z=np.array(z);initial=np.array([.1,np.log(1/np.log(2))])
        def fun(x):return -genpareto.logpdf(z,x[0],scale=np.exp(x[1])).mean()+.02*(x[0]/.2)**2+.02*x[1]**2
        opt=minimize(fun,initial,method='L-BFGS-B',bounds=[(0,.45),(-4,4)],options=dict(maxiter=200,ftol=1e-12,gtol=1e-8))
        assert np.isfinite(opt.x).all();shrink=len(set(times))/(len(set(times))+288);xi=shrink*opt.x[0];beta=np.exp(shrink*opt.x[1]+(1-shrink)*initial[1]);excess=beta/(1-xi)
        meta.update(xi=float(xi),beta=float(beta),optimizer_success=bool(opt.success),upper_tail_mean=float(excess))
    truncated=.1*q[0]+.1*q[8]+.05*(q[0]+2*q[1:8].sum(0)+q[8]);width=np.maximum.reduce([q[8]-q[7],.01*q[4],np.ones_like(q[4])])
    return {'truncated_mean':truncated,'gpd_mean':truncated+.1*width*excess},meta

def run():
    path=OUT/'quantiles.json'
    if not path.exists():write(OUT/'distribution_status.json',dict(status='pending',reason='Native quantile manifest not yet available'));return
    registry=read(path);d=Data();rows=[]
    for model,paths in registry.items():
        if not all(str(o) in paths for o in DEV):rows.append(dict(model=model,status='pending',reason='Incomplete DEV native quantiles'));continue
        for o in DEV:
            q=native(paths,o);b=s.baseline(d.values,o);gate=b/(b+THRESHOLDS[1]);directions={}
            centers=decisions(q)
            for n,p in centers.items():directions['decision_'+n]=np.clip(gate*(p-q[4]),-.5*b,.5*b)
            race,trace,pits=retrieval(d.values[:o],o,paths,q)
            for n,p in race.items():directions[n]=np.clip(p-q[4],-.5*b,.5*b)
            if pits:
                for n,p in pits[0].items():directions['pit_'+n]=np.clip(gate*(p-pits[1][n.rsplit('_',1)[1]]),-.5*b,.5*b)
            tails,tm=tail(d.values[:o],o,paths,q)
            for n,p in tails.items():directions[n]=np.clip(gate*(p-b),-.5*b,.5*b)
            for n,a in directions.items():
                target=OUT/'directions'/f'{model}_{n}'/f'{o}.npy';target.parent.mkdir(parents=True,exist_ok=True);np.save(target,a)
            record=dict(model=model,origin=o,native_path=paths[str(o)],native_sha256=sha(ROOT/paths[str(o)]),directions=list(directions),retrieval=trace,tail=tm)
            rows.append(record);print('DISTRIBUTION_DEV',TRACK,model,o,len(directions),flush=True)
    write(OUT/'distribution_status.json',dict(status='built',records=rows,source=sha(__file__),heldout_scored=False))

if __name__=='__main__':run()
