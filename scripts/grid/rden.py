import numpy as np, pandas as pd
D='/home/claude/aie1903-datacompetition-26ay/competition-data/'
Yg=pd.read_csv(D+'grid_273/grid_train.csv').iloc[:,1:].to_numpy(float)
cdf=pd.read_csv(D+'cell_30/cell_30_train.csv'); Yc=cdf.iloc[:,1:].to_numpy(float)
mem=pd.read_csv(D+'grid_273/grid_cell_membership.csv'); print(mem.head(2))
gcols=list(pd.read_csv(D+'grid_273/grid_train.csv',nrows=1).columns[1:]); ccols=list(cdf.columns[1:])
par=np.array([ccols.index(mem.set_index(mem.columns[0]).loc[g].iloc[0]) for g in gcols])
def Rof(Y,eps):
    day=lambda d: Y[2+288*d:2+288*d+286]
    wk=np.median(np.stack([day(d) for d in range(1,6)]),0); su=day(0)
    lr=np.log(su+eps)-np.log(wk+eps); ker=np.ones(25)/25
    lrs=np.stack([np.convolve(np.r_[lr[-12:,c],lr[:,c],lr[:12,c]],ker,'same')[12:-12] for c in range(Y.shape[1])],1)
    lrs=np.vstack([lrs,lrs[-2:]]); return lrs[(np.arange(1728,2017)-2)%288], wk
Rg,wkg=Rof(Yg,1e3); Rc,wkc=Rof(Yc,1e3)
print('Rg matches saved:',np.abs(Rg-np.load('Rg.npy')).max())
# features: normalized weekday hourly log-profile
def prof(wk):
    h=np.log(wk[:286].reshape(-1,286)[0][:282].reshape(47,6,-1).mean(1)+1e3) if False else None
    x=np.log(wk+1e3); hb=np.stack([x[i*12:(i+1)*12].mean(0) for i in range(23)]); return (hb-hb.mean(0)).T  # (n,23)
Fg=prof(wkg); lvl=np.log(wkg.mean(0)+1e3)
K=np.arange(273); rng=np.random.default_rng(0); fold=rng.integers(0,5,273)
def knnR(train_idx,test_idx,k=15):
    out=np.zeros((289,len(test_idx)))
    for j,g in enumerate(test_idx):
        d=np.sum((Fg[train_idx]-Fg[g])**2,1)+0.5*(lvl[train_idx]-lvl[g])**2
        nn=train_idx[np.argsort(d)[:k]]; out[:,j]=Rg[:,nn].mean(1)
    return out
Rk=np.zeros_like(Rg)
for f in range(5):
    tr=K[fold!=f]; te=K[fold==f]; Rk[:,te]=knnR(tr,te)
Rp=Rc[:,par]
def r2(a,b): return 1-np.sum((a-b)**2)/np.sum((a-a.mean())**2)
print('OOF R2 of grid R from: parent cell R %.3f | kNN profile %.3f'%(r2(Rg,Rp),r2(Rg,Rk)))
X=np.stack([Rp.ravel(),Rk.ravel(),np.ones(Rg.size)],1); co,*_=np.linalg.lstsq(X,Rg.ravel(),rcond=None); Rpred=(X@co).reshape(Rg.shape)
print('combo coef',np.round(co,3),'R2 %.3f'%r2(Rg,Rpred))
# by size
for lo,hi in [(0,1e4),(1e4,1e5),(1e5,1e6),(1e6,1e9)]:
    m=(wkg.mean(0)>=lo)&(wkg.mean(0)<hi); print(' size %.0e-%.0e n=%d R2 %.3f  sd raw %.3f sd pred %.3f'%(lo,hi,m.sum(),r2(Rg[:,m],Rpred[:,m]),Rg[:,m].std(),Rpred[:,m].std()))
np.save('Rpred_grid.npy',Rpred); np.save('par.npy',par)
