import numpy as np, pandas as pd
exec(open('/home/claude/w/bandmix_test.py').read().split("print('have FOURCORE")[0])
Rg=np.load('Rg.npy'); Rh=np.where((G9>=2e6)&(Rg<0),0.5*Rg,Rg)
clk=((np.arange(289)-2)%288)[:,None]*np.ones((1,273)); hr=clk*5/60
tmpl=pd.read_csv('/home/claude/new/grid273_GCAND9_LAYERED_STEP_S20_M05_B15_20261122.csv'); cols=tmpl.columns[1:]
for nm,m in [('NIGHT0006',(hr<6)),('DAY0918',(hr>=9)&(hr<18)),('EVE1824',(hr>=18))]:
    for st in [0.1,-0.1]:
        Pn=G9*np.exp(st*Rh*m); r,rel=rmest(Pn)
        print('%s step %+.1f: RMSE proj %.0f (G9 554520) resid %.2f, pts %.2f, mean |logchg| %.4f'%(nm,st,r,rel,m.mean(),np.abs(st*Rh*m).mean()))
m=hr<6; Pn=G9*np.exp(0.1*Rh*m); o=tmpl.copy(); o[cols]=Pn
fn='/home/claude/out/grid273_GCAND12_NIGHTSTEP010_20261124.csv'; o.to_csv(fn,index=False)
c=pd.read_csv(fn); print(c.shape, np.isfinite(c.iloc[:,1:].to_numpy()).all(), c.iloc[:,1:].to_numpy().min(), 'night ratio q05 %.3f q95 %.3f'%(np.quantile((Pn/G9)[m],.05),np.quantile((Pn/G9)[m],.95)))
