import numpy as np
exec(open('/home/claude/c/chull2.py').read().split("C7=np.array")[0])
for k,f,s in [('CAND6','cell30_CAND6_WKSTEP010_SMALLMID_20261122.csv',[416388.7755,858793.9667,33.1745,30.0937,25.5211]),
 ('CAND10','cell30_CAND10_XGRIDCOV_INDSUM_MIDSMALL020_20261122.csv',[415708.0681,859162.9832,32.9730,29.9461,25.5753]),
 ('CAND11','cell30_CAND11_HULL_C3_072_C10_028_20261123.csv',[416033.5239,858844.7489,33.0807,30.0365,25.5124]),
 ('CZC','cell30_CZC_SATLEVEL_BIG12_MID06_20261121.csv',[420022.4642,843768.2272,35.9060,32.9196,26.0434])]:
    PP[k]=lc('/home/claude/c/'+f); OFF2[k]=s
B=PP['CAND3']; ED=[1e5,3e5,6e5,1e6,2e6]; Z=np.digitize(B,ED)
L=lambda x:np.log(np.maximum(x,1))
names=[k for k in PP]; F=[];T=[]
for k in names:
    r=L(PP[k])-L(B); F.append([r[Z==z].mean() for z in range(6)]+[np.abs(r).mean()]); T.append(np.array(OFF2[k]))
F=np.array(F);T=np.array(T); ref=np.array(OFF2['CAND3'])
print('files',len(names))
for k,f,t in zip(names,F,T): print('%-18s'%k[:18],np.round(f,3),np.round((t/ref-1)*100,2))
D=(T/ref-1)*100
keep=F[:,6]<0.11
X=F[keep]; Yd=D[keep]; nk=[n for n,k in zip(names,keep) if k]
print('\nfit on',len(nk),'files')
mn=['MAE','RMSE','MAPE','M3','M6']
for lam in [1e-3,1e-2]:
  for m in range(5):
    def fit(Xa,ya): return np.linalg.solve(Xa.T@Xa+lam*np.eye(Xa.shape[1]),Xa.T@ya)
    g=fit(X,Yd[:,m]); res=[]
    for i in range(len(nk)):
        msk=np.arange(len(nk))!=i; gi=fit(X[msk],Yd[msk,m]); res.append(X[i]@gi-Yd[i,m])
    print('lam %g %-5s coef/band(%%per unit log)'%(lam,mn[m]),np.round(g,1),' LOO rmse %.2f  (spread %.2f)'%(np.sqrt(np.mean(np.square(res))),Yd[:,m].std()))
