"""Dense, strictly causal native-distribution calibration; no portal labels."""
import gc,os,time
import torch
from experts import base_variants as variants
from distribution_decision_round import prefix_scales,decision
from round06_protocol import *

MEMORY=sorted(set(range(360,1728,72))|set(ORIGINS))
EXPERTS=[('timesfm','raw'),('timesfm','log1p'),('chronos','log1p')]
METHODS=['none','pit_global','pit_level','shift_global','shift_level']

def inverse(q,u):
    pos=np.clip((u-.1)*10,0,8);lo=np.minimum(pos.astype(int),7);f=pos-lo
    return np.take_along_axis(q,lo,axis=0)*(1-f)+np.take_along_axis(q,lo+1,axis=0)*f

def pit(q,y):
    less=(q<y[None]).sum(0);equal=(q==y[None]).sum(0);lo=np.clip(less-1,0,7)
    a=np.take_along_axis(q,lo[None],axis=0)[0];b=np.take_along_axis(q,(lo+1)[None],axis=0)[0]
    u=.1*(lo+1)+.1*np.divide(y-a,b-a,out=np.zeros_like(y),where=b>a)
    u=np.where(less==0,.1,np.where(less==9,.9,u))
    return np.clip(np.where(equal>0,.1*(less+1+(equal-1)/2),u),.1,.9)

def wquantile(v,w,levels):
    v=v.ravel();w=w.ravel();order=np.argsort(v);v=v[order];w=w[order]
    return np.interp(levels,np.cumsum(w)/w.sum(),v)

def groups(q):return (q[4]>=THRESHOLDS[0]).astype(int)+(q[4]>=THRESHOLDS[1]).astype(int)

def fitted_calibrations(qs,values,o):
    # Preserve all forecast leads, but deduplicate their shared target timestamps.
    previous=[s for s in qs if s<o];times=[];qq=[];ys=[]
    for s in previous:
        n=min(289,o-s);start=max(0,o-1152-s)
        if start>=n:continue
        times.extend(range(s+start,s+n));qq.append(qs[s][:,start:n]);ys.append(values[s+start:s+n])
    if not times:return {},dict(last_label=None,unique_times=0)
    ts=np.array(times);unique,counts=np.unique(ts,return_counts=True)
    weight=np.broadcast_to((1/counts[np.searchsorted(unique,ts)])[:,None],(len(ts),CELLS))
    q=np.concatenate(qq,axis=1);y=np.concatenate(ys);u=pit(q,y);g=groups(q)
    residual=(y-q[4])/np.maximum(q[8]-q[0],np.maximum(.1*q[4],1))
    levels=np.arange(1,10)/10;params={}
    for method in METHODS[1:]:
        rows=[]
        for group in range(3) if method.endswith('level') else [-1]:
            mask=np.ones_like(g,dtype=bool) if group==-1 else g==group
            mass=float(weight[mask].sum());days=mass/(288*CELLS);shrink=days/(days+2)
            if mass==0:value=levels if method.startswith('pit') else 0.
            elif method.startswith('pit'):value=(1-shrink)*levels+shrink*wquantile(u[mask],weight[mask],levels)
            else:value=float(shrink*np.clip(wquantile(residual[mask],weight[mask],[.5])[0],-.5,.5))
            rows.append(dict(group=group,value=np.asarray(value).tolist(),effective_days=days,shrink=shrink))
        params[method]=rows
    assert ts.max()<o
    return params,dict(last_label=int(ts.max()),unique_times=len(unique),memory_origins=previous)

def apply(q,method,parameters):
    if method=='none' or not parameters:return q.copy()
    group=groups(q);result=q.copy()
    for row in parameters[method]:
        mask=np.ones_like(group,dtype=bool) if row['group']==-1 else group==row['group']
        if method.startswith('pit'):
            u=np.broadcast_to(np.array(row['value'])[:,None,None],q.shape);changed=inverse(q,u)
        else:
            delta=np.clip(row['value']*np.maximum(q[8]-q[0],np.maximum(.1*q[4],1)),-.25*q[4],.25*q[4]);changed=np.maximum(q+delta[None],0)
        result[:,mask]=changed[:,mask]
    assert np.isfinite(result).all() and (np.diff(result,axis=0)>=-1e-7).all()
    return result

def main():
    register();out=OUT/'calibration';out.mkdir(exist_ok=True)
    reg=dict(source=sha(__file__),adapter_source=sha(ROOT/'experts/base_variants.py'),experts=[list(x) for x in EXPERTS],origins=MEMORY,
        context=1152,clock=True,group='joint',methods=METHODS,prior_days=2,memory_rows=1152,
        fixed_weight=.25,correction_clip=.5,confidence_arms=[False,True],exposed_history=True,
        papers=['https://arxiv.org/abs/2501.04970','https://arxiv.org/abs/2310.14838'])
    path=out/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    torch.set_num_threads(4);torch.manual_seed(42);variants.MODELROOT=Path(os.environ.get('AIE_MODELS','/root/aie1903/models'))
    d=Data();rows=[]
    for family in ['timesfm','chronos']:
        model=variants.model_load(family)
        for f,transform in EXPERTS:
            if f!=family:continue
            name=f'{f}_{transform}';cache=out/'native'/name;cache.mkdir(parents=True,exist_ok=True);qs={};inferences=[]
            for o in MEMORY:
                old=RUN/'round05_20261101/hybrid'/name/f'quantiles_{o}.npy';p=cache/f'quantiles_{o}.npy'
                if old.exists():q=np.load(old);provenance=dict(reused=str(old.relative_to(ROOT)),sha256=sha(old))
                elif p.exists():q=np.load(p);provenance=read(cache/f'{o}.json')
                else:
                    tick=time.perf_counter();q,levels=variants.predict(model,f,d,o,dict(transform=transform,context=1152,group='joint',clock=True));np.testing.assert_allclose(levels,np.arange(1,10)/10)
                    q=np.sort(q,axis=0);np.save(p,q);provenance=dict(seconds=time.perf_counter()-tick,origin=o,last_context=o-1)
                    print('CALIBRATION_NATIVE06',TRACK,name,o,provenance['seconds'],flush=True)
                write(cache/f'{o}.json',provenance);qs[o]=q;inferences.append(dict(origin=o,**provenance))
            points={method:{} for method in METHODS};records=[];confidence={}
            for o in ORIGINS:
                params,info=fitted_calibrations(qs,d.values,o)
                changed=d.values.copy();changed[o:]=1e12;other,oi=fitted_calibrations(qs,changed,o);assert params==other and info==oi
                scale,freq=prefix_scales(d.values[:o]);b=baseline(o)
                for method in METHODS:
                    q=apply(qs[o],method,params);points[method][o]=decision(q,scale,freq)
                confidence[o]=1/(1+(qs[o][6]-qs[o][2])/np.maximum(b,THRESHOLDS[0]))
                records.append(dict(origin=o,parameters=params,**info))
            write(cache/'calibration.json',dict(records=records,inferences=inferences,future_label_invariance=True))
            for method in METHODS:
                for shrink in [False,True]:
                    predictions={o:baseline(o)+.25*(confidence[o] if shrink else 1.)*np.clip(points[method][o]-baseline(o),-.5*baseline(o),.5*baseline(o)) for o in ORIGINS}
                    rows.append(save(f'calibration/{name}_{method}_confidence{shrink}',predictions))
        del model;gc.collect();torch.cuda.empty_cache()
    write(out/'result.json',dict(rows=rows))

if __name__=='__main__':main()
