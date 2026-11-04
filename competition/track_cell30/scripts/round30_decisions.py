"""Two-risk decisions from frozen predictive quantiles; no percentage metric loss."""
from round30_cpu import *
from scipy.ndimage import uniform_filter1d,median_filter
from scipy.optimize import brentq

SOURCES={
    'timesfm_log':RUN/'round05_20261101/hybrid/timesfm_log1p',
    'chronos_log':RUN/'round05_20261101/hybrid/chronos_log1p',
    'toto':RUN/'toto25b_fixed_20261101'}

def decision(q,scale,mae_weight):
    # Nine supplied quantiles, not samples from a calibrated full distribution.
    # Use a piecewise-linear inverse CDF with constant tails as an explicit approximation.
    levels=np.r_[0,np.arange(1,10)/10,1];vals=np.concatenate([q[:1],q,q[-1:]],0)
    mu=np.sum(.5*(vals[1:]+vals[:-1])*np.diff(levels)[:,None,None],axis=0)
    lo=q[0].copy();hi=q[-1].copy()
    for _ in range(45):
        p=.5*(lo+hi);cdf=np.zeros_like(p)
        for j in range(10):
            frac=np.clip((p-vals[j])/np.maximum(vals[j+1]-vals[j],1e-8),0,1)
            # Flat tails/quantile intervals correspond to jumps in the CDF.
            frac=np.where(vals[j+1]==vals[j],(p>=vals[j]).astype(float),frac)
            cdf+=np.diff(levels)[j]*frac
        grad=mae_weight*(2*cdf-1)/scale[0]+(1-mae_weight)*(p-mu)/scale[1]**2
        hi=np.where(grad>0,p,hi);lo=np.where(grad>0,lo,p)
    return .5*(lo+hi)

def run():
    d=Data();aa=load();rows=[];cache={};scales={}
    for o in ALL:
        pack=mature(d,aa,o)
        if pack is None:
            # Cold start scale only uses the observed preceding-day forecast errors.
            y=d.values[288:o];b=d.values[:o-288];scales[o]=two(y,b)
        else:scales[o]=two(pack['y'],pack['b'],weights(pack['t']))
        for name,folder in SOURCES.items():
            q=np.load(folder/f'quantiles_{o}.npy');assert q.shape==(9,289,30)
            q=np.maximum.accumulate(q,axis=0)
            for mw in [.25,.5,.75]:cache[name,mw,o]=decision(q,scales[o],mw)
    configs=[dict(name=f'{name}_mae{mw}_mix{amount}',source=name,mae_weight=mw,amount=amount)
        for name,mw,amount in itertools.product(SOURCES,[.25,.5,.75],[.25,.5,1.])]
    write(OUT/'decisions/protocol.json',dict(configs=configs,source=sha(__file__),scales={str(o):v.tolist() for o,v in scales.items()},
        assumption='piecewise linear quantile function with flat unobserved tails',automatic_submission=False))
    for cfg in configs:
        folder=OUT/'decisions'/cfg['name'];folder.mkdir(parents=True,exist_ok=True);ps={}
        for o in ALL:
            b=aa[o]['b'];p=(1-cfg['amount'])*b+cfg['amount']*cache[cfg['source'],cfg['mae_weight'],o]
            assert np.isfinite(p).all() and p.min()>=0;np.save(folder/f'prediction_{o}.npy',p);ps[o]=p
        row=dict(**cfg,report=assess(d,aa,ps));write(folder/'result.json',row);rows.append(row)
    for kind,width,amount in itertools.product(['mean','median'],[13,49,97],[.5,1.]):
        name=f'smooth_{kind}_{width}_a{amount}';folder=OUT/'decisions'/name;folder.mkdir(parents=True,exist_ok=True);ps={}
        for o in ALL:
            b=aa[o]['b'];smooth=uniform_filter1d(b,width,axis=0,mode='nearest') if kind=='mean' else median_filter(b,size=(width,1),mode='nearest')
            p=b+amount*(smooth-b);ps[o]=p;np.save(folder/f'prediction_{o}.npy',p)
        row=dict(name=name,kind=kind,width=width,amount=amount,report=assess(d,aa,ps));write(folder/'result.json',row);rows.append(row)
    write(OUT/'decisions/screen.json',dict(rows=rows,complete=True));print('DECISIONS30',len(rows),flush=True)

if __name__=='__main__':run()
