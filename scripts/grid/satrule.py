import numpy as np, pandas as pd
exec(open('/home/claude/w/todstep2.py').read().split("for nm,m in blocks.items()")[0])
D='/home/claude/aie1903-datacompetition-26ay/competition-data/'
Yg=pd.read_csv(D+'grid_273/grid_train.csv').iloc[:,1:].to_numpy(float)
def shape(Y,dsel,eps=1e3):
    day=lambda d: Y[2+288*d:2+288*d+286]
    mt=np.median(np.stack([day(d) for d in range(1,5)]),0)
    lr=np.log(day(dsel)+eps)-np.log(mt+eps); ker=np.ones(25)/25
    lrs=np.stack([np.convolve(np.r_[lr[-12:,c],lr[:,c],lr[:12,c]],ker,'same')[12:-12] for c in range(Y.shape[1])],1)
    lrs=np.vstack([lrs,lrs[-2:]]); return lrs[(np.arange(1728,2017)-2)%288]
Rfri=shape(Yg,5)
G6=P['GCAND6']; wk=np.log(G9/np.maximum(G6,1e-9))   # weekend adjustment already inside G9
day=(hr>=6)&(hr<18); eve=hr>=18; e1=hr<3; e2=(hr>=3)&(hr<6)
def build(b_eve):
    Aw=wk.copy()
    Aw=np.where(day,wk+0.1*Rh,Aw)
    Aw=np.where(e2,wk+0.1*Rh,Aw)
    Aw=np.where(eve,b_eve*Rfri,Aw)
    return G6*np.exp(Aw)
for b in [0,0.3,0.5]:
    C=build(b); r,rel=rmest(C); print('eve Friday coef %.1f: RMSE proj %.0f (G9 554520, DAY probe 554118) resid %.2f'%(b,r,rel))
C=build(0.3); o=tmpl.copy(); o[cols]=C
fn='/home/claude/out/grid273_GSAT_RULE_DAYSUN_EVEFRI_20261125.csv'; o.to_csv(fn,index=False)
print('saved; ratio vs G9 by block:',{k:round(float(np.median((C/G9)[m])),4) for k,m in [('day',day),('eve',eve),('00-03',e1),('03-06',e2)]})
mse_day=554118.1257**2; mse9=554520.3197**2
for nm,b,use_e2 in [('eve drop-Sun only',0,False),('eve drop-Sun + 03-06 step',0,True),('eve Fri0.3 + 03-06',0.3,True)]:
    Aw=wk.copy()
    if use_e2: Aw=np.where(e2,wk+0.1*Rh,Aw)
    Aw=np.where(eve,b*Rfri,Aw); C=G6*np.exp(Aw)       # no day change here
    r,rel=rmest(C); dm=r**2-mse9
    print('%-28s non-day part RMSE proj %.0f resid %.2f -> combined with exact day: %.0f'%(nm,r,rel,np.sqrt(mse_day+dm)))
C=build(0.0); o=tmpl.copy(); o[cols]=C
fn='/home/claude/out/grid273_GCAND13_SATRULE_DAYSUN_EVEWKD_20261125.csv'; o.to_csv(fn,index=False)
c=pd.read_csv(fn); print('final', c.shape, np.isfinite(c.iloc[:,1:].to_numpy()).all(), {k:round(float(np.median((C/G9)[m])),4) for k,m in [('day',day),('eve',eve),('00-03',e1),('03-06',e2)]})
