import numpy as np, pandas as pd
exec(open('/home/claude/w/bandmix_test.py').read().split("print('have FOURCORE")[0])
G6=P['GCAND6']; Rg=np.load('Rg.npy'); Rp=np.load('Rpred_grid.npy')
Ld=np.log(np.maximum(G6,1)); s=0.35
w1=1/(1+np.exp(-(Ld-np.log(1e4))/s)); w2=1/(1+np.exp(-(Ld-np.log(1e5))/s)); t=2.0*(1-w1)+0.5*(w1-w2)+1.5*w2
half=lambda R:np.where((G6>=2e6)&(R<0),0.5*R,R)
G9r=G6*np.exp(0.1*t*half(Rg)); print('G9 recon vs file: max rel %.2e (lin vs exp form)'%np.max(np.abs(G9r/G9-1)))
for b1,b2 in [(1,1),(1.5,1),(2,1),(1.5,0.5),(2,0.5),(2.5,0.5),(1,0.5),(3,0.5)]:
    Rn=b1*Rp+b2*(Rg-Rp); C=G6+t*(G6*np.exp(0.1*half(Rn))-G6)  # same linear-step form as G9
    r,rel=rmest(C); print('b_pred %.1f b_idio %.1f : RMSE proj %.0f (G9 554520) resid %.2f'%(b1,b2,r,rel))
