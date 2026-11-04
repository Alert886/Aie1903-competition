"""Hierarchically shrunk, per-grid multiplicative bias calibration."""
from round15_balanced import *

def bias_measure(y,b,w):
    w=np.broadcast_to(w[:,None],b.shape);den=w.sum()
    mw=[w*(y>0)/np.maximum(y,1)*100/max((w*(y>0)).sum(),1),
        w*(y>=1e4)/np.maximum(y,1)*100/max((w*(y>=1e4)).sum(),1),
        w*(y>=1e5)/np.maximum(y,1)*100/max((w*(y>=1e5)).sum(),1)]
    def raw(beta):
        e=b*(1+beta)-y;a=abs(e);s=np.sign(e);rmse=np.sqrt((w*e*e).sum()/den)
        v=np.array([(w*a).sum()/den,rmse,*[(v*a).sum() for v in mw]])
        g=np.stack([(w*s*b).sum(0)/den,(w*e*b).sum(0)/den/max(rmse,1e-12),*[(v*s*b).sum(0) for v in mw]])
        return v,g
    ref=raw(np.zeros(CELLS))[0]
    def normalized(beta):
        v,g=raw(beta);return v/ref,g/ref[:,None]
    return normalized

def fit_bias(pack,penalty,groups):
    y,b,tt,gg=[pack[k] for k in ['y','b','times','groups']];_,ix,c=np.unique(tt,return_inverse=True,return_counts=True);w=1/c[ix]
    sels=[np.ones(len(y),bool)]+[gg==g for g in np.unique(gg)]
    funcs=[bias_measure(y[s],b[s],w[s]) for s in sels];cache={}
    def calc(beta):
        key=tuple(beta)
        if cache.get('key')!=key:
            pairs=[f(beta) for f in funcs];cache.update(key=key,v=np.concatenate([v for v,j in pairs]),j=np.concatenate([j for v,j in pairs]))
        return cache['v'],cache['j']
    def objective(beta):
        v,j=calc(beta);center=beta.copy()
        for group in np.unique(groups):center[groups==group]-=beta[groups==group].mean()
        reg=penalty*np.mean(beta**2+center**2)/.03**2;grad=2*penalty*(beta+center)/(CELLS*.03**2)
        return v[:5].mean()+reg,j[:5].mean(0)+grad
    r=minimize(objective,np.zeros(CELLS),jac=True,method='SLSQP',bounds=[(-.03,.03)]*CELLS,
        constraints=[dict(type='ineq',fun=lambda x:1.002-calc(x)[0],jac=lambda x:-calc(x)[1])],options=dict(maxiter=120,ftol=1e-10))
    accepted=bool(r.success and calc(r.x)[0].max()<=1.002001 and objective(r.x)[0]<1)
    beta=r.x if accepted else np.zeros(CELLS)
    return beta,dict(beta=beta.tolist(),accepted=accepted,success=bool(r.success),message=str(r.message),last_label=int(tt.max()),fit_ratios=calc(r.x)[0].tolist(),groups=groups.tolist())

def run_bias():
    d=Data();aa={o:load(o) for o in ALL};zz={o:np.zeros((*aa[o]['b'].shape,1)) for o in ALL};rows=[]
    for penalty in [.01,.1,1.]:
        ps={};records=[];name=f'grid_bias_p{penalty}';folder=OUT/'grid_bias'/name;folder.mkdir(parents=True,exist_ok=True);started=time.monotonic()
        for o,a in aa.items():
            pack=mature_full(d,aa,zz,o)
            if pack is None:ps[o]=a['b'].copy();records.append(dict(origin=o,fit=False));continue
            groups=np.digitize(d.values[:o].mean(0),[1e4,1e5]);beta,info=fit_bias(pack,penalty,groups)
            delta=a['b']*beta;support=max(min(289,o-s) for s in ORIGINS if s<o);delta[support:]=0
            ps[o]=np.maximum(a['b']+delta,1);records.append(dict(origin=o,support=support,**info));print('FITBIAS15',name,o,info['accepted'],flush=True)
        for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
        row=dict(name=name,penalty=penalty,records=records,seconds=time.monotonic()-started,**assess(ps,aa),source=sha(__file__))
        write(folder/'result.json',row);rows.append(row);write(OUT/'grid_bias.json',dict(rows=rows,complete=len(rows)==3,adaptive_followup=True))
        print('BIAS15',name,row['comparison'],row['qualifies'],row['stable'],flush=True)

if __name__=='__main__':run_bias()
