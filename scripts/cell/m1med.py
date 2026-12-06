import numpy as np
exec(open('/home/claude/c/cbank.py').read())
O=[861,1150,1439]
def met(p,y):
    e=np.abs(p-y); r=e/y; return np.array([e.mean(),np.sqrt((e**2).mean()),100*r.mean(),100*r[y>=3e5].mean(),100*r[y>=1e6].mean()])
L=lambda x:np.log(np.maximum(x,1))
def sig(o,w=3):
    # historical log-volatility per cell x clock: sd across prior days of (log y - day mean) at clock +-w
    out=np.zeros((289,30)); nd=o//288
    for j in range(289):
        t=o+j; idx=[t-288*d+dd for d in range(1,nd+1) for dd in range(-w,w+1) if 0<=t-288*d+dd<o]
        V=L(Y[idx]); out[j]=V.std(0)
    return out
S={o:sig(o) for o in O}
B={o:FX[f'oof_{o}'] for o in O}; YY={o:Y[o:o+289] for o in O}; REF={o:met(B[o],YY[o]) for o in O}
# also residual-based sigma: |log(y/oof)| typical by cell x clock-bin from other windows
print('mean sigma^2 %.4f'%np.mean([S[o]**2 for o in O]))
def curve(f):
    for lam in [0.1,0.2,0.4,0.7,1.0]:
        I=np.mean([(1-met(f(o,lam),YY[o])/REF[o])*100 for o in O],0); print('   lam %.1f  gain%% MAE %.3f RMSE %.3f MAPE %.3f M3 %.3f M6 %.3f'%(lam,*I))
ms=np.mean([np.mean(S[o]**2) for o in O])
print('UNIFORM shrink exp(-lam*mean s2)'); curve(lambda o,l:B[o]*np.exp(-l*ms))
print('SIGMA-AWARE shrink exp(-lam*s2)  [(-1)-median of lognormal]'); curve(lambda o,l:B[o]*np.exp(-l*S[o]**2))
print('SIGMA-AWARE, only where B<1e6'); curve(lambda o,l:B[o]*np.exp(-l*S[o]**2*(B[o]<1e6)))
