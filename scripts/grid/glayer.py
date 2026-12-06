import numpy as np, pandas as pd
exec(open('/home/claude/w/ghull3.py').read().split("names=[k for k")[0])
P['GCAND8']=load('/home/claude/new/grid273_GCAND8_SATSHAPE_STEP2_20261122.csv'); GOFF['GCAND8']=[127827.5158,554531.4160,350.6242,47.9955,40.9757]
PPg={k:P[k] for k in GOFF}; anchor='GCAND7'; pa=PPg[anchor].ravel(); ks=[k for k in PPg if k!=anchor]
A=np.stack([PPg[k].ravel()-pa for k in ks],1); ma=GOFF[anchor][1]**2
inner=np.array([(GOFF[k][1]**2-ma-np.mean((PPg[k].ravel()-pa)**2))/2 for k in ks])
def rm(c):
    d=c.ravel()-pa; coef,*_=np.linalg.lstsq(A,d,rcond=None); rel=np.linalg.norm(A@coef-d)/max(np.linalg.norm(d),1e-9); return np.sqrt(ma+2*coef@inner+np.mean(d**2)),rel
G6,G7=PPg['GCAND6'],PPg['GCAND7']; Ld=np.log(np.maximum(G6,1)); s=0.35
w1=1/(1+np.exp(-(Ld-np.log(1e4))/s)); w2=1/(1+np.exp(-(Ld-np.log(1e5))/s))
for tl,tm,th in [(2.0,0.5,1.5),(2.0,0.6,1.4),(1.8,0.5,1.3),(2.0,0.75,1.5),(1.5,0.5,1.5)]:
    t=tl*(1-w1)+tm*(w1-w2)+th*w2; c=G6+t*(G7-G6); r,rel=rm(c)
    print('small %.1f mid %.2f big %.1f  RMSE est %.0f (G7 %.0f)  resid %.2f  share small/mid/big %.2f/%.2f/%.2f'%(tl,tm,th,r,GOFF['GCAND7'][1],rel,(1-w1).mean(),(w1-w2).mean(),w2.mean()))
t=2.0*(1-w1)+0.5*(w1-w2)+1.5*w2; c=np.maximum(G6+t*(G7-G6),1.0)
g=pd.read_csv('/home/claude/new/grid273_GCAND7_SATSHAPE_FLAT010_HALFBIG_20261121.csv'); cols=g.columns[1:]; o=g.copy(); o[cols]=c
o.to_csv('/home/claude/new/grid273_GCAND9_LAYERED_STEP_S20_M05_B15_20261122.csv',index=False); print('saved GCAND9', np.isfinite(c).all(), c.min())
