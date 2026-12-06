import numpy as np
from scipy.optimize import minimize
exec(open('/home/claude/w/hull2.py').read().split("if __name__")[0])
P['GCAND7']=load('/home/claude/new/grid273_GCAND7_SATSHAPE_FLAT010_HALFBIG_20261121.csv'); GOFF['GCAND7']=[127761.3756,554774.1113,361.8163,47.7785,40.9920]
names=[k for k in P if k not in SPEC]; n=len(names)
S=np.array([GOFF[k] for k in names]); mse=S[:,1]**2
D=np.array([[np.mean((P[a]-P[b])**2) for b in names] for a in names]); G=(mse[:,None]+mse[None,:]-D)/2
def sc(w): s=w@S; s[1]=np.sqrt(max(w@G@w,0)); return s
OPP=np.array([127865.2052,556124.9096])   # best opponent MAE / RMSE (single-board bests)
g7=S[names.index('GCAND7')]
def solve(m5cap, mapecap=None):
    cons=[{'type':'eq','fun':lambda x:x[:-1].sum()-1},
          {'type':'ineq','fun':lambda x:(1-sc(x[:-1])[0]/OPP[0])*100-x[-1]},
          {'type':'ineq','fun':lambda x:(1-sc(x[:-1])[1]/OPP[1])*100-x[-1]},
          {'type':'ineq','fun':lambda x:m5cap-(x[:-1]@S)[4]}]
    if mapecap: cons.append({'type':'ineq','fun':lambda x:mapecap-(x[:-1]@S)[2]})
    best=None
    for s in range(40):
        x0=np.r_[np.random.default_rng(s).dirichlet(np.ones(n)),0]
        r=minimize(lambda x:-x[-1],x0,constraints=cons,bounds=[(0,1)]*n+[(-50,50)],method='SLSQP',options={'maxiter':1000})
        if r.success and (best is None or r.x[-1]>best.x[-1]): best=r
    return best.x[:-1]
print('GCAND7 margins vs best opponent: MAE %.3f%%  RMSE %.3f%%'%tuple((1-g7[:2]/OPP)*100))
for tag,m5,mp in [('M5 <= GCAND7 (40.992), MAPE <= GCAND7',40.992,361.82),('M5 <= GCAND7, MAPE free',40.992,None),('M5 <= 41.30 (R84 level), MAPE free',41.30,None)]:
    w=solve(m5,mp); s=sc(w)
    print('\n'+tag); [print('   %.3f %s'%(v,k)) for k,v in sorted(zip(names,w),key=lambda z:-z[1]) if v>2e-3]
    print('   guaranteed MAE %.1f RMSE %.1f(exact) MAPE<=%.1f M4<=%.3f M5<=%.3f'%tuple(s),'| margins MAE %.3f%% RMSE %.3f%%'%tuple((1-s[:2]/OPP)*100))
    np.save('gh3_%s.npy'%tag[:6].replace(' ','').replace('<','').replace('=',''),w)
np.save('gh3_names.npy',np.array(names))
