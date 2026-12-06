exec(open('/home/claude/w/final.py').read().split("CFG={")[0])
import pandas as pd
PS=np.load('pseudoR84.npy'); src['R84']=(lambda o:PS[O.index(o)],None)
pm1728['R84']=pd.read_csv('grid273_GCAND2_R84_CVSTABLE_MIX_20261120.csv').iloc[:,1:].to_numpy(float)
E=[0,3,10,30,100,300,1e3,3e3,1e4,3e4,1e5,1e6,1e12]; SS=np.exp(np.linspace(np.log(0.02),np.log(1.3),60))
def mape(p,y): m=y>0; return 100*(np.abs(p[m]-y[m])/y[m]).mean()
def fitm(P,Yv,K):
    par={}
    for kk in np.unique(K):
        for i in range(len(E)-1):
            m=(P>=E[i])&(P<E[i+1])&(K==kk)&(Yv>0)
            if m.sum()<30: continue
            L=(np.abs(P[m][None,:]*SS[:,None]-Yv[m])/Yv[m]).sum(1); par[(kk,i)]=SS[L.argmin()]
    return par
def appm(P,K,par,fb):
    out=P.copy()
    for i in range(len(E)-1):
        for kk in np.unique(K):
            m=(P>=E[i])&(P<E[i+1])&(K==kk); out[m]=P[m]*par.get((kk,i),fb.get((0,i),1.0))
    return out
def run(b,n):
    res=[];preds={}
    for te in O:
        tr=[o for o in O if o!=te]
        P=np.concatenate([get(b,o) for o in tr]); Yv=np.concatenate([Y[o:o+289] for o in tr])
        fb=fitm(P,Yv,np.zeros(P.shape,int)); par=fitm(P,Yv,kf(tr,n) if n>1 else np.zeros(P.shape,int))
        pt=appm(get(b,te),kf([te],n) if n>1 else np.zeros(get(b,te).shape,int),par,fb); preds[te]=pt
        res.append(mape(pt,Y[te:te+289]))
    return res,preds
for b in ['V12','R84','NCR','V5','M100K']:
    base=[mape(get(b,o),Y[o:o+289]) for o in O]
    for n in [1,3]:
        r,_=run(b,n); print(b,'n',n,'base val',np.round(base,1),'-> spec',np.round(r,2),'mean %.2f'%np.mean(r))
