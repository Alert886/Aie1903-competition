import numpy as np, itertools
exec(open('/home/claude/w/bank.py').read())
PS=np.load('pseudoR84.npy'); src['R84']=(lambda o:PS[O.index(o)],None)
ED=[1e3,1e4,1e5,1e6]; NB=5
V={o:{b:src[b][0](o) for b in ['R84','FOURCORE','V12','NCR']} for o in O}
Z={o:np.digitize(V[o]['R84'],ED) for o in O}
REF={o:metrics(V[o]['R84'],Y[o:o+289]) for o in O}
def mix(o,W):  # W: dict expert-> array(NB)
    B=V[o]['R84']; P=B.copy()
    for e,w in W.items(): P=P+w[Z[o]]*(V[o][e]-B)
    return P
def gains(W,ws): return np.array([(1-metrics(mix(o,W),Y[o:o+289])/REF[o])*100 for o in ws])
def obj(W,ws): I=gains(W,ws); return min(I.mean(0).min(),I.min(0).min()+0.0)
EX=['FOURCORE','V12','NCR']; grid=[0,0.1,0.2,0.3,0.4,0.5]
def search(ws):
    W={e:np.zeros(NB) for e in EX}; best=obj(W,ws)
    for it in range(3):
        for e in EX:
            for z in range(NB):
                for v in grid:
                    T={k:x.copy() for k,x in W.items()}; T[e][z]=v; s=obj(T,ws)
                    if s>best+1e-6: best,W=s,T
    return W,best
W,b=search(O); print('fit-all min gain %.3f'%b); [print(' ',e,W[e]) for e in EX]; print('  gains per window\n',np.round(gains(W,O),3))
H=[]
for h in O:
    tr=[o for o in O if o!=h]; Wh,_=search(tr); r=gains(Wh,[h])[0]; H.append(r); print('LOWO hold',h,np.round(r,3),{e:Wh[e].tolist() for e in EX})
print('LOWO mean',np.round(np.mean(H,0),3),'worst',np.round(np.min(H,0),3))
np.save('bandmix_W.npy',np.stack([W[e] for e in EX]))
