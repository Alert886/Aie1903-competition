import numpy as np
exec(open('/home/claude/w/bank.py').read())
from scipy.optimize import minimize
PS=np.load('pseudoR84.npy'); src['R84']=(lambda o:PS[O.index(o)],None)
BS=['GPU1','V2','V5','V12','R70','FOURCORE','AGGCORE','M100K','BALNAT','NCR']
for o in O:
    y=Y[o:o+289]; B=src['R84'][0](o); Dk=np.stack([(src[b][0](o)-B).ravel() for b in BS],1); e=(B-y).ravel()
    ref=metrics(B,y)
    for cap in [0.3]:
        Q=Dk.T@Dk/len(e); q=Dk.T@e/len(e)
        r=minimize(lambda w:(w@Q@w+2*w@q)/1e9,np.zeros(len(BS)),jac=lambda w:(2*Q@w+2*q)/1e9,bounds=[(-cap,cap)]*len(BS),method='L-BFGS-B'); w=r.x
        C=B+(Dk@w).reshape(B.shape)
        out=['full']
        print(o,'cap',cap,'sum|w| %.2f'%np.abs(w).sum())
        for thr in [0,1e5,5e5,1e6]:
            Cr=np.where(B>=thr,C,B) if thr>0 else C; Cr=np.maximum(Cr,0)
            print('   revert<%.0e gain%% %s'%(thr,np.round((1-metrics(Cr,y)/ref)*100,2)))
