import numpy as np
exec(open('/home/claude/tr/bandreg.py').read().split("B=PP['CAND3']")[0])
names=list(PP); S=np.array([OFF2[k] for k in names]); mse=S[:,1]**2
D=np.array([[np.mean((PP[a]-PP[b])**2) for b in names] for a in names]); G=(mse[:,None]+mse[None,:]-D)/2
print(len(names),'files; best single RMSE',S[:,1].min())
from scipy.optimize import minimize
for cap in [0.0,0.5,1,2,4]:
    n=len(names); lo=-cap
    r=minimize(lambda w:w@G@w,np.ones(n)/n,jac=lambda w:2*G@w,constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],bounds=[(lo,1+cap)]*n,method='SLSQP',options={'maxiter':2000})
    w=r.x; print('cap %.1f RMSE %.1f  sum|w| %.2f'%(cap,np.sqrt(w@G@w),np.abs(w).sum()), ' top:',[(names[i],round(w[i],2)) for i in np.argsort(-np.abs(w))[:5]])
Gs=G/1e11
for cap in [0.0,0.3,0.6,1,2]:
    n=len(names)
    best=None
    for s0 in range(5):
        x0=np.random.default_rng(s0).dirichlet(np.ones(n))
        r=minimize(lambda w:w@Gs@w,x0,jac=lambda w:2*Gs@w,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)}],bounds=[(-cap,1+cap)]*n,method='SLSQP',options={'maxiter':3000,'ftol':1e-15})
        if best is None or r.fun<best.fun: best=r
    w=best.x; print('cap %.1f RMSE %.1f sum|w| %.2f'%(cap,np.sqrt(w@G@w),np.abs(w).sum()),[(names[i],round(w[i],2)) for i in np.argsort(-np.abs(w))[:6]])
