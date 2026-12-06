import numpy as np, pandas as pd, glob
exec(open('/home/claude/c/cbank.py').read()); Yc=Y.copy(); cmet=metrics
exec(open('/home/claude/w/bank.py').read()); Yg=Y.copy(); gmet=metrics
Mx=np.load('Mx.npy'); PS=np.load('/home/claude/w/pseudoR84.npy'); O=[861,1150,1439]
S_hist=Yg@Mx; clk=lambda rows:(np.asarray(rows)-2)%288
def ratio_profile(o,win=6):
    rows=np.arange(o); rat=Yc[:o]/np.maximum(S_hist[:o],1); prof=np.zeros((288,30))
    for k in range(288):
        sel=rows[np.abs(((clk(rows)-k+144)%288)-144)<=win]; prof[k]=np.median(rat[sel],0)
    return prof
cell_of=Mx.argmax(1)
def smooth(x,h):
    if h==0: return x
    k=np.ones(2*h+1)/(2*h+1); xp=np.pad(x,((h,h),(0,0)),mode='edge'); return np.stack([np.convolve(xp[:,j],k,'valid') for j in range(x.shape[1])],1)
pre={}
for i,o in enumerate(O):
    G=PS[i]; prof=ratio_profile(o); Xg=prof[clk(np.arange(o,o+289))]*(G@Mx); C=FX[f'oof_{o}']
    pre[o]=(G,np.log(np.maximum(C,1))-np.log(np.maximum(Xg,1)))
REF={o:gmet(pre[o][0],Yg[o:o+289]) for o in O}
print('log(cell/implied) stats per window: mean %s sd %s'%(np.round([pre[o][1].mean() for o in O],3),np.round([pre[o][1].std() for o in O],3)))
res=[]
for lam in [0.1,0.2,0.3,0.5]:
  for h in [0,6,24]:
    for clip in [0.1,0.3]:
      I=[]
      for o in O:
        G,lr=pre[o]; k=np.clip(smooth(lr,h),-clip,clip)*lam; Gn=G*np.exp(k[:,cell_of]); I.append((1-gmet(Gn,Yg[o:o+289])/REF[o])*100)
      I=np.array(I); res.append((I.mean(0).min(),lam,h,clip,I.mean(0),I.min(0)))
res.sort(key=lambda z:-z[0])
for r in res[:8]: print('lam %.1f h %2d clip %.1f  mean%% %s  worst %s'%(r[1],r[2],r[3],np.round(r[4],3),np.round(r[5],3)))
