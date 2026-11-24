import numpy as np
exec(open('/home/claude/w/ghull9.py').read().split("print(len(names)")[0])
from scipy.optimize import minimize
i9=names.index('GCAND9')
for mapecap in [359.53,380,400,430]:
    best=None
    for s0 in range(30):
        x0=np.r_[np.random.default_rng(s0).dirichlet(np.ones(n)),0]
        cons=[{'type':'eq','fun':lambda x:x[:-1].sum()-1},
              {'type':'ineq','fun':lambda x:(1-sc(x[:-1])[0]/R[0])*100-x[-1]},
              {'type':'ineq','fun':lambda x:(1-sc(x[:-1])[1]/R[1])*100-x[-1]},
              {'type':'ineq','fun':lambda x:mapecap-sc(x[:-1])[2]},
              {'type':'ineq','fun':lambda x:R[3]-sc(x[:-1])[3]},
              {'type':'ineq','fun':lambda x:R[4]-sc(x[:-1])[4]}]
        r=minimize(lambda x:-x[-1],x0,constraints=cons,bounds=[(0,1)]*n+[(-5,5)],method='SLSQP',options={'maxiter':800})
        if r.success and (best is None or r.x[-1]>best.x[-1]): best=r
    w=best.x[:-1]; s=sc(w)
    print('MAPE cap %.0f: min(MAE,RMSE) gain %.3f%%'%(mapecap,best.x[-1]),np.round(s,4),[(names[i][:28],round(w[i],3)) for i in np.argsort(-w)[:4]])
