import numpy as np, pandas as pd
exec(open('/home/claude/tr/caff.py').read().split("print(len(names)")[0])
from scipy.optimize import minimize
Gs=G/1e11; n=len(names)
r=minimize(lambda w:w@Gs@w,np.ones(n)/n,jac=lambda w:2*Gs@w,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)}],bounds=[(0,1)]*n,method='SLSQP',options={'maxiter':3000,'ftol':1e-16})
w=r.x; w[w<1e-4]=0; w/=w.sum(); print({names[i]:round(w[i],4) for i in np.nonzero(w)[0]}, 'exact RMSE %.1f'%np.sqrt(w@G@w), 'linear-bound others',np.round(w@S,4))
Prm=sum(w[i]*PP[names[i]] for i in np.nonzero(w)[0])
tmpl=pd.read_csv('/home/claude/c/cell30_CAND11_HULL_C3_072_C10_028_20261123.csv'); cols=tmpl.columns[1:]
def save(P,f): o=tmpl.copy(); o[cols]=P; o.to_csv('/home/claude/out/'+f,index=False); print('saved',f,np.isfinite(P).all(),P.min())
save(Prm,'cell30_RMSE_HULL_AFFINE055_CZC045_20261124.csv')
# MAPE/M3 hunter upgrade
Rt=np.load('/home/claude/c/Rt.npy'); H=PP['MAPE_HUNTER_WK']
xr=PP['CAND10']/PP['CAND3']
for b,g in [(0.2,1.5)]:
    Hn=H*np.exp(b*Rt)*xr**g
    print('hunter step R +%.1f xcov %.1f: median ratio %.4f q05 %.3f q95 %.3f'%(b,g,np.median(Hn/H),np.quantile(Hn/H,.05),np.quantile(Hn/H,.95)))
    save(Hn,'cell30_MAPEM3_HUNTERWK_R020_XCOV150_20261124.csv')
