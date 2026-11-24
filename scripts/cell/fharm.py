import numpy as np
exec(open('fband.py').read().split("for e in EXP: print")[0])
def harm(o,days,K,trend=False):
    t=np.arange(o-288*days,o); tt=np.arange(o,o+289); out=np.zeros((289,30))
    def X(tv):
        cols=[np.ones(len(tv))]+[f(2*np.pi*k*tv/288) for k in range(1,K+1) for f in (np.sin,np.cos)]
        if trend: cols.append((tv-o)/2880)
        return np.stack(cols,1)
    A=X(t); B=X(tt)
    for c in range(30):
        y=L(Y[t,c]); w=np.linspace(0.5,1.5,len(t)); co=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]; out[:,c]=np.exp(B@co)
    return out
for days in [2,3]:
    for K in [6,12,24,48]:
        P={o:harm(o,days,K) for o in O}
        g=np.mean([(1-met(P[o],YY[o])/REF[o])*100 for o in O],0)
        bl=[]
        for a in [0.1,0.2,0.3]:
            I=np.array([(1-met(np.exp((1-a)*L(BASE[o])+a*L(P[o])),YY[o])/REF[o])*100 for o in O]); bl.append((a,np.round(I.mean(0),3),np.round(I.min(0),3)))
        print('days %d K %2d alone %s'%(days,K,np.round(g,2)),' | blends',bl[0],bl[1])
