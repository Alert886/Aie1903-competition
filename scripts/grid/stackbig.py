import numpy as np
exec(open('/home/claude/w/ghull9.py').read().split("print(len(names)")[0])
from scipy.optimize import minimize
G9=P['GCAND9']; anchor='GCAND9'
ks=[k for k in names if k!='GCAND9' and k not in ('grid273_MASKED1E4_SIGMA_DECISION_20261120','grid273_MASKED1E5_SIGMA_DECISION_20261120')]
ks=[k for k in ks if k in P]
ma=GOFF[anchor][1]**2
Dfull=np.stack([(P[k]-G9).ravel() for k in ks],1)
inner=np.array([(GOFF[k][1]**2-ma-np.mean(Dfull[:,i]**2))/2 for i,k in enumerate(ks)])  # <e9, F_k-G9>
print(len(ks),'directions')
for thr in [1e9,5e5,1e6,2e6]:
    g=(G9.ravel()>=thr).astype(float) if thr<1e9 else np.ones(G9.size)
    Dm=Dfull*g[:,None]
    # <e9, Dm_k> approximated by full inner product (error from small points ignored) ; quantify ignored part
    ign=np.sqrt(np.mean((Dfull*(1-g)[:,None])**2,0))
    Q=Dm.T@Dm/Dm.shape[0]
    for cap in [0.3,0.6,1.0]:
        n=len(ks); f=lambda w:(ma+2*w@inner+w@Q@w)/1e10
        r=minimize(f,np.zeros(n),jac=lambda w:(2*inner+2*Q@w)/1e10,bounds=[(-cap,cap)]*n,method='L-BFGS-B')
        w=r.x; print('gate>=%.0e cap %.1f: RMSE %.0f (G9 554520)  sum|w| %.2f  rms ignored-part of dirs max %.0f'%(thr,cap,np.sqrt(r.fun*1e10),np.abs(w).sum(),(ign*np.abs(w)).sum()))
