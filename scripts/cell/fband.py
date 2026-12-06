import numpy as np
exec(open('/home/claude/c/cbank.py').read())
z=np.load('/mnt/user-data/uploads/AIE1903/relay/dl/cell_dump.npz')
O=[861,1150,1439]
def get(name,o):
    f,n=name.split('|'); return z[f'{f}|{n}_{o}']
EXP=['xcov3_cell|c2_ind','xcov2_cell|c2_sum','moeseg2_cell|four2','moeseg2_cell|seg6','wkcov2_cell|c2_cov1','moe2_cell|dyn','xcov2_cell|tf_sum']
def met(p,y):
    e=np.abs(p-y); r=e/y; return np.array([e.mean(),np.sqrt((e**2).mean()),100*r.mean(),100*r[y>=3e5].mean(),100*r[y>=1e6].mean()])
L=lambda x:np.log(np.maximum(x,1))
BASE={o:FX[f'oof_{o}'] for o in O}; YY={o:Y[o:o+289] for o in O}; REF={o:met(BASE[o],YY[o]) for o in O}
for e in EXP: print('%-28s val gain vs Clean7 %%'%e, np.round(np.mean([(1-met(get(e,o),YY[o])/REF[o])*100 for o in O],0),2))
BANDS=[(0,1),(1,3),(3,9),(9,145)]
def bandsplit(D):  # D (289,30) log-diff -> list of band components
    F=np.fft.rfft(D,axis=0); out=[]
    for a,b in BANDS:
        G=np.zeros_like(F); G[a:b]=F[a:b]; out.append(np.fft.irfft(G,n=289,axis=0))
    return out
DIF={(e,o):bandsplit(L(get(e,o))-L(BASE[o])) for e in EXP for o in O}
def pred(W,o):  # W (nexp, nband)
    s=L(BASE[o]).copy()
    for i,e in enumerate(EXP):
        for b in range(len(BANDS)): s+=W[i,b]*DIF[(e,o)][b]
    return np.exp(s)
def score(W,ws):
    I=np.array([(1-met(pred(W,o),YY[o])/REF[o])*100 for o in ws]); return min(I.mean(0).min(),I.min(0).min()),I
grid=[-0.2,0,0.1,0.2,0.3,0.5,0.7]
def search(ws,tied):
    W=np.zeros((len(EXP),len(BANDS))); best=score(W,ws)[0]
    for it in range(3):
        for i in range(len(EXP)):
            for b in ([None] if tied else range(len(BANDS))):
                for v in grid:
                    T=W.copy()
                    if tied: T[i,:]=v
                    else: T[i,b]=v
                    s=score(T,ws)[0]
                    if s>best+1e-6: best,W=s,T
    return W,best
for tied in [True,False]:
    W,b=search(O,tied); print('\n','TIME-DOMAIN (same weight all bands)' if tied else 'FOURIER-BAND weights','fit-all min gain %.3f'%b); print(np.round(W,2))
    H=[]
    for h in O:
        Wh,_=search([o for o in O if o!=h],tied); H.append(score(Wh,[h])[1][0])
    print(' LOWO mean %s worst %s'%(np.round(np.mean(H,0),3),np.round(np.min(H,0),3)))
