import numpy as np
from scipy.optimize import minimize
exec(open('/home/claude/w/hull2.py').read().split("if __name__")[0])
add={'GCAND7':('grid273_GCAND7_SATSHAPE_FLAT010_HALFBIG_20261121.csv',[127761.3756,554774.1113,361.8163,47.7785,40.9920]),
     'GCAND8':('grid273_GCAND8_SATSHAPE_STEP2_20261122.csv',[127827.5158,554531.4160,350.6242,47.9955,40.9757]),
     'GCAND9':('grid273_GCAND9_LAYERED_STEP_S20_M05_B15_20261122.csv',[127746.4239,554520.3197,359.5243,47.7513,40.9896])}
for k,(f,s) in add.items(): P[k]=load('/home/claude/new/'+f); GOFF[k]=s
names=[k for k in P if k not in SPEC]; n=len(names)
S=np.array([GOFF[k] for k in names]); mse=S[:,1]**2
D=np.array([[np.mean((P[a]-P[b])**2) for b in names] for a in names]); G=(mse[:,None]+mse[None,:]-D)/2
def sc(w): s=w@S; s[1]=np.sqrt(max(w@G@w,0)); return s
R=np.array(GOFF['GCAND9'])
def solve(prio,R=R):
    best=None
    for s0 in range(30):
        x0=np.r_[np.random.default_rng(s0).dirichlet(np.ones(n)),0]
        cons=[{'type':'eq','fun':lambda x:x[:-1].sum()-1}]+[{'type':'ineq','fun':lambda x,m=m:(1-sc(x[:-1])[m]/R[m])*100/prio[m]-x[-1]} for m in range(5)]
        r=minimize(lambda x:-x[-1],x0,constraints=cons,bounds=[(0,1)]*n+[(-50,50)],method='SLSQP',options={'maxiter':800})
        if r.success and (best is None or r.x[-1]>best.x[-1]): best=r
    return best.x[:-1],best.x[-1]
print(len(names),'files')
for prio in [np.ones(5), np.array([1,1,10,1,1])]:
    w,t=solve(prio); s=sc(w)
    print('\nprio',prio,'min gain %.4f%%'%t); [print('  %.3f %s'%(v,k)) for k,v in sorted(zip(names,w),key=lambda z:-z[1]) if v>2e-3]
    print('  scores',np.round(s,4),' gain% ',np.round((1-s/R)*100,4))
