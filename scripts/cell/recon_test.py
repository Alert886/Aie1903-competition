exec(open('recon.py').read().split("pre={}")[0])
import pandas as pd
G9d=pd.read_csv('/home/claude/new/grid273_GCAND9_LAYERED_STEP_S20_M05_B15_20261122.csv'); cols=G9d.columns[1:]; GG=G9d[cols].to_numpy(float)
C10=pd.read_csv('/home/claude/c/cell30_CAND10_XGRIDCOV_INDSUM_MIDSMALL020_20261122.csv').iloc[:,1:].to_numpy(float)
prof=ratio_profile(1728); Xg=prof[clk(np.arange(1728,1728+289))]*(GG@Mx); LR=np.log(np.maximum(C10,1))-np.log(np.maximum(Xg,1))
print('test log(cell/implied): mean %.3f sd %.3f'%(LR.mean(),LR.std()))
exec(open('/home/claude/w/ghull9.py').read().split("print(len(names)")[0])
PPg={k:P[k] for k in GOFF}; anchor='GCAND9'; pa=PPg[anchor].ravel(); ks=[k for k in PPg if k!=anchor]
A=np.stack([PPg[k].ravel()-pa for k in ks],1); ma=GOFF[anchor][1]**2
inner=np.array([(GOFF[k][1]**2-ma-np.mean((PPg[k].ravel()-pa)**2))/2 for k in ks])
def rmest(c):
    d=c.ravel()-pa; coef,*_=np.linalg.lstsq(A,d,rcond=None); rel=np.linalg.norm(A@coef-d)/max(np.linalg.norm(d),1e-9); return np.sqrt(ma+2*coef@inner+np.mean(d**2)),rel
for lam,h,cap in [(0.1,24,1e9),(0.1,6,1e9),(0.15,24,2e6),(0.2,24,2e6),(0.1,24,2e6)]:
    k=np.clip(smooth(LR,h),-0.3,0.3)*lam; f=np.exp(k[:,cell_of]); f=np.where(GG<cap,f,1.0); Gn=GG*f
    r,rel=rmest(Gn); print('lam %.2f h %d cap %.0e : RMSE proj %.0f (G9 %.0f) resid %.2f | median|f-1| %.4f'%(lam,h,cap,r,GOFF['GCAND9'][1],rel,np.median(np.abs(f-1))))
print('--- demeaned (shape only) variants')
for dm in ['global','cell']:
  LRd=LR-LR.mean() if dm=='global' else LR-LR.mean(0,keepdims=True)
  for lam,h in [(0.1,24),(0.1,6),(0.2,6)]:
    k=np.clip(smooth(LRd,h),-0.3,0.3)*lam; f=np.exp(k[:,cell_of]); Gn=GG*f; r,rel=rmest(Gn)
    print(dm,'lam %.2f h %d : RMSE proj %.0f resid %.2f'%(lam,h,r,rel))
LRd=LR-LR.mean(0,keepdims=True); k=np.clip(smooth(LRd,24),-0.3,0.3)*0.1; f=np.exp(k[:,cell_of]); Gn=GG*f
print('final factor: q01 %.4f q50 %.4f q99 %.4f, mean %.5f'%(np.quantile(f,.01),np.median(f),np.quantile(f,.99),f.mean()))
o=G9d.copy(); o[cols]=Gn; fn='/home/claude/out/grid273_GCAND11_CELLRECON_SHAPE_L010_20261123.csv'; o.to_csv(fn,index=False)
c=pd.read_csv(fn); print(c.shape, np.isfinite(c.iloc[:,1:].to_numpy()).all(), c.iloc[:,1:].to_numpy().min(), (c.columns==G9d.columns).all())
