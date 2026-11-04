"""In-sample oracle diagnostic of the frozen expert span; NEVER a candidate."""
from round30_cpu import *

def run():
    d=Data();aa=load();y=np.stack([d.values[o:o+289] for o in ORIGINS])/1e6
    b=np.stack([aa[o]['b'] for o in ORIGINS])/1e6;p=np.stack([aa[o]['p'] for o in ORIGINS])/1e6
    ref=np.array([two(yy,bb) for yy,bb in zip(y,b)]);n=y.shape[1]*y.shape[2];k=p.shape[-1];rows=[]
    for mode in ['global','load','cell']:
        if mode=='cell':g=np.broadcast_to(np.eye(30)[None,None,:,:],(*y.shape,30))
        else:g=gate(b*1e6,mode)
        groups=g.shape[-1];start=np.zeros((groups,k));start[:,0]=1;start=np.r_[start.ravel(),1.]
        def calc(x):
            c=x[:-1].reshape(groups,k);pred=np.einsum('ftck,ftcg,gk->ftc',p,g,c,optimize=True);e=pred-y
            mae=abs(e).mean((1,2));rms=np.sqrt((e*e).mean((1,2)));ratios=np.array([np.mean(mae/ref[:,0]),np.mean(rms/ref[:,1])])
            wm=np.sign(e)/ref[:,0,None,None]/(6*n)
            wr=e/(rms*ref[:,1])[:,None,None]/(6*n)
            grad=np.stack([np.einsum('ftc,ftck,ftcg->gk',w,p,g,optimize=True).ravel() for w in [wm,wr]])
            return ratios,grad
        sums=np.zeros((groups,groups*k+1))
        for j in range(groups):sums[j,j*k:(j+1)*k]=1
        def constraints(x):return np.r_[x[-1]-calc(x)[0],sums@x-.75,1.25-sums@x]
        def jac(x):return np.concatenate([np.column_stack([-calc(x)[1],np.ones(2)]),sums,-sums])
        result=minimize(lambda x:(x[-1],np.r_[np.zeros(groups*k),1.]),start,jac=True,method='SLSQP',
            bounds=[(0,1.25)]*(groups*k)+[(0,2)],constraints=[dict(type='ineq',fun=constraints,jac=jac)],
            options=dict(maxiter=250,ftol=1e-9))
        ratios=calc(result.x)[0];r=dict(mode=mode,success=bool(result.success),message=str(result.message),iterations=int(result.nit),
            gains=dict(zip(KEYS[:2],(100*(1-ratios)).tolist())),violation=float(max(0,-constraints(result.x).min())),
            diagnostic_only=True,uses_evaluation_labels=True,promotable=False)
        rows.append(r);print('CAPACITY30',r,flush=True)
    write(OUT/'capacity_diagnostic.json',dict(rows=rows,note='Optimistically fits all six evaluation targets; demonstrates only this restricted expert family, not a universal accuracy bound. No predictions exported.'))

if __name__=='__main__':run()
