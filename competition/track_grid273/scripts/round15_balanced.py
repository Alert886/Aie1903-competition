"""All-time-point, signed bounded fitting with mean and worst-metric goals."""
from round15_conditioned import *

def mature_full(d,aa,zz,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);tt=np.arange(s,s+n);take=tt>=o-1152
        if take.any():rows.append((d.values[s:s+n][take],aa[s]['b'][:n][take],zz[s][:n][take],tt[take],np.full(take.sum(),s)))
    if not rows:return None
    return dict(zip(['y','b','z','times','groups'],[np.concatenate(x) for x in zip(*rows)]))

def fit_balanced(pack,penalty,mode,signed=True):
    y,b,z,tt,gg=[pack[k] for k in ['y','b','z','times','groups']];_,ix,c=np.unique(tt,return_inverse=True,return_counts=True);w=1/c[ix];m=z.shape[-1]
    selections=[np.ones(len(y),bool)]+[gg==g for g in np.unique(gg) if (gg==g).sum()>=24]
    funcs=[metric_function(y[s],b[s],z[s],w[s]) for s in selections];cache={}
    def calc(beta):
        key=tuple(beta)
        if cache.get('key')!=key:
            pairs=[f(beta) for f in funcs];cache.update(key=key,v=np.concatenate([v for v,j in pairs]),j=np.concatenate([j for v,j in pairs]))
        return cache['v'],cache['j']
    # Auxiliary magnitudes make the signed L1 constraint smooth and exact.
    def objective(x):
        beta=x[:m];v,j=calc(beta);value=x[-1] if mode=='minimax' else v[:5].mean();grad=np.zeros_like(x)
        grad[:m]=2*penalty*beta+(0 if mode=='minimax' else j[:5].mean(0))
        if mode=='minimax':grad[-1]=1
        return value+penalty*np.dot(beta,beta),grad
    size=2*m+(mode=='minimax');lin=np.zeros((2*m+1,size));lin[:m,:m]=-np.eye(m);lin[:m,m:2*m]=np.eye(m);lin[m:2*m,:m]=np.eye(m);lin[m:2*m,m:2*m]=np.eye(m);lin[-1,m:2*m]=-1
    offset=np.zeros(2*m+1);offset[-1]=.5
    def guard(x):return 1.002-calc(x[:m])[0]
    def guard_jac(x):return np.pad(-calc(x[:m])[1],((0,0),(0,size-m)))
    cons=[dict(type='ineq',fun=lambda x:offset+lin@x,jac=lambda x:lin),dict(type='ineq',fun=guard,jac=guard_jac)]
    if mode=='minimax':
        def mc(x):return x[-1]-calc(x[:m])[0][:5]
        def mj(x):
            j=np.pad(-calc(x[:m])[1][:5],((0,0),(0,size-m)));j[:,-1]=1;return j
        cons.append(dict(type='ineq',fun=mc,jac=mj))
    start=np.r_[np.zeros(2*m),1.] if mode=='minimax' else np.zeros(2*m)
    bounds=[(-.25 if signed else 0,.25)]*m+[(0,.25)]*m+([(0,2)] if mode=='minimax' else [])
    r=minimize(objective,start,jac=True,method='SLSQP',bounds=bounds,constraints=cons,options=dict(maxiter=180,ftol=1e-10))
    beta=r.x[:m];v,j=calc(beta);accepted=bool(r.success and np.abs(beta).sum()<=.500001 and v.max()<=1.002001 and objective(r.x)[0]<1)
    if mode=='minimax':accepted=accepted and r.x[-1]>=v[:5].max()-1e-6
    return beta if accepted else np.zeros(m),dict(beta=(beta if accepted else np.zeros(m)).tolist(),accepted=bool(accepted),success=bool(r.success),message=str(r.message),last_label=int(tt.max()),fit_ratios=v.tolist())

def run_balanced():
    d=Data();aa={o:load(o) for o in ALL};zz={o:conditional_basis(d,aa,o,'joint') for o in ALL};rows=[]
    for mode in ['mean','minimax']:
        for penalty in [.01,.1]:
            ps={};records=[];name=f'signed_{mode}_p{penalty}';folder=OUT/'balanced'/name;folder.mkdir(parents=True,exist_ok=True);started=time.monotonic()
            for o,a in aa.items():
                pack=mature_full(d,aa,zz,o)
                if pack is None:ps[o]=a['b'].copy();records.append(dict(origin=o,fit=False));continue
                beta,info=fit_balanced(pack,penalty,mode);delta=zz[o]@beta;support=max(min(289,o-s) for s in ORIGINS if s<o);delta[support:]=0
                ps[o]=np.maximum(a['b']+delta,1);records.append(dict(origin=o,support=support,**info));print('FITBAL15',name,o,info['accepted'],flush=True)
            for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
            row=dict(name=name,mode=mode,penalty=penalty,records=records,seconds=time.monotonic()-started,**assess(ps,aa),source=sha(__file__))
            write(folder/'result.json',row);rows.append(row);write(OUT/'balanced.json',dict(rows=rows,complete=len(rows)==4,adaptive_followup=True))
            print('BALANCED15',name,row['comparison'],row['qualifies'],row['stable'],flush=True)

if __name__=='__main__':run_balanced()
