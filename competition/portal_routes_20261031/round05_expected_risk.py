"""Remove the quadratic-RMSE approximation from distribution point decisions.

MM solves the expected global RMSE term; quantile quadrature/mask prevalence
remain approximations. No target beyond the training cutoff enters the solver.
"""
from round05_protocol import *
from distribution_decision_round import prefix_scales,root

def weighted_root(q,w,curvature):
    mean=q.mean(0);prefix=np.cumsum(w,axis=0);total=prefix[-1]
    plus=(2*prefix-total)/len(q)+curvature*(q-mean)
    ix=np.argmax(plus>=0,axis=0)[None]
    value=np.take_along_axis(q,ix,axis=0)[0]
    before=np.take_along_axis(prefix-w,ix,axis=0)[0]
    minus=(2*before-total)/len(q)+curvature*(value-mean)
    answer=np.where(minus<=0,value,mean-(2*before-total)/(len(q)*curvature))
    return np.clip(answer,q[0],q[-1])

def expected_risk(q,scales,frequency):
    q=np.sort(q,axis=0)
    w=np.full_like(q,1/max(scales['MAE'],1e-12))
    for key,mask,f in zip(KEYS[2:],[q>0,q>=THRESHOLDS[0],q>=THRESHOLDS[1]],frequency):
        if f>0:w+=100*mask/(np.maximum(q,1e-6)*f*max(scales[key],1e-12))
    rms_scale=max(scales['RMSE'],1e-12)
    p=weighted_root(q,w,1/rms_scale**2)
    def score(p):return float(np.mean(w*abs(p[None]-q))+np.sqrt(np.mean((p[None]-q)**2))/rms_scale)
    trace=[score(p)]
    for _ in range(40):
        rms=max(np.sqrt(np.mean((p[None]-q)**2)),1e-12)
        new=weighted_root(q,w,1/(rms_scale*rms));value=score(new)
        assert value<=trace[-1]+1e-8*max(1,abs(trace[-1])),(value,trace[-1])
        relative=np.max(abs(new-p)/np.maximum(abs(p),1));p=new;trace.append(value)
        if relative<1e-7:break
    return p,dict(iterations=len(trace)-1,objective_before=trace[0],objective_after=trace[-1],
        last_relative_update=float(relative),converged=bool(relative<1e-7))

def main():
    register();d=Data();folder=OUT/'expected_risk';folder.mkdir(exist_ok=True)
    write(folder/'registration.json',dict(source=sha(__file__),max_iterations=40,tolerance=1e-7,
        weight=.2,confidence_arms=[False,True],purpose='Matched removal of the quadratic RMSE surrogate',exposed_history=True))
    rng=np.random.default_rng(42);q=np.sort(rng.uniform(1,20,(9,5,3)),axis=0);w=rng.uniform(.1,1,q.shape)
    np.testing.assert_allclose(weighted_root(q,w,.1),root(q,w,.1),rtol=1e-10,atol=1e-10)
    rows=[]
    for family in ['chronos','timesfm']:
        for transform in ['raw','log1p']:
            name=f'{family}_{transform}';points={};records=[]
            for o in ORIGINS:
                q=np.load(OUT/'hybrid'/name/f'quantiles_{o}.npy');scale,freq=prefix_scales(d.values[:o])
                p,info=expected_risk(q,scale,freq);points[o]=p;records.append(dict(origin=o,**info))
            for confidence in [False,True]:
                label=f'{name}_confidence{confidence}';out=folder/label;out.mkdir(exist_ok=True);predictions={}
                for o in ORIGINS:
                    q=np.load(OUT/'hybrid'/name/f'quantiles_{o}.npy');b=baseline(o)
                    weight=1/(1+(q[6]-q[2])/np.maximum(b,THRESHOLDS[0])) if confidence else 1.
                    predictions[o]=b+.2*weight*np.clip(points[o]-b,-.25*b,.25*b)
                    np.save(out/f'prediction_{o}.npy',predictions[o])
                row=dict(name=label,records=records,**result(predictions));rows.append(row)
                print('EXPECTED_RISK05',TRACK,label,row['comparison'],flush=True)
    write(folder/'result.json',dict(rows=rows,closed_form_vs_bisection=True))

if __name__=='__main__':main()
