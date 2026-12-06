"""Known recent state propagated with damping; no observations arrive inside forecast."""
from round31_new_routes import *

def predict(d,o,b,cfg):
    v=d.values[:o];n=cfg['recent']
    # Extend the known forecast's local slope backwards to align recent observations.
    t=np.arange(12);x=t-t.mean();slope=x@b[:12]/(x@x);intercept=b[:12].mean(0)-slope*t.mean()
    reference=intercept[None,:]+np.arange(-n,0)[:,None]*slope
    innovation=np.median(v[-n:]-reference,axis=0)
    if cfg['decay']=='estimated':
        difference=v[288:]-v[:-288];center=np.median(difference,axis=0);r=difference-center
        scale=np.maximum(np.median(abs(r),axis=0)*1.4826,1);r=np.clip(r,-4*scale,4*scale)
        numerator=(r[:-1]*r[1:]).sum(0);denominator=(r[:-1]**2).sum(0)
        shared=float(numerator.sum()/max(denominator.sum(),1));shrink=len(r)/(len(r)+288)
        phi=np.clip(shrink*numerator/np.maximum(denominator,1)+(1-shrink)*shared,0,.95)
    else:phi=np.full(30,np.exp(-1/cfg['decay']))
    correction=cfg['amount']*innovation[None,:]*phi[None,:]**np.arange(1,290)[:,None]
    return np.maximum(0,b+correction),dict(innovation=innovation.tolist(),phi=phi.tolist(),last_label=o-1)

def run():
    d=Data();aa=load();rows=[];configs=[dict(name=f'recent{n}_decay{decay}_a{amount}',recent=n,decay=decay,amount=amount)
        for n,decay,amount in itertools.product([1,3,12],['estimated',6,24],[.5,1.])]
    write(OUT/'state/protocol.json',dict(configs=configs,source=sha(__file__),followup='rapid residual autocorrelation decay',automatic_submission=False))
    for cfg in configs:
        folder=OUT/'state'/cfg['name'];folder.mkdir(parents=True,exist_ok=True);ps={}
        for o in ALL:
            p,model=predict(d,o,aa[o]['b'],cfg);ps[o]=p;np.save(folder/f'prediction_{o}.npy',p);write(folder/f'model_{o}.json',model)
        row=dict(**cfg,folder=folder.relative_to(OUT).as_posix(),report=assess(d,aa,ps));write(folder/'result.json',row);rows.append(row)
    write(OUT/'state/screen.json',dict(rows=rows,complete=True));print('STATE31',len(rows),flush=True)

if __name__=='__main__':run()
