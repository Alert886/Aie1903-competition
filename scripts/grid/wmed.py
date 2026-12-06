exec(open('/home/claude/w/mapespec.py').read().split("for b in ['V12'")[0])
def wmed_pred(o,w=2,days=None,q=0.5):
    out=np.zeros((289,273))
    for j in range(289):
        t=o+j; idx=[]; k=t-288; d=0
        while k-w>=0 and (days is None or d<days):
            idx+=[k+dd for dd in range(-w,w+1) if 0<=k+dd<o]; k-=288; d+=1
        V=Y[idx]  # (m,273)
        for g in range(273):
            v=V[:,g]; v=v[v>0]
            if len(v)==0: out[j,g]=0; continue
            v=np.sort(v); wt=1/v; c=np.cumsum(wt); out[j,g]=v[np.searchsorted(c,q*c[-1])]
    return out
import itertools
for w,days in [(2,None),(2,14),(1,7),(3,None)]:
    r=[mape(wmed_pred(o,w,days),Y[o:o+289]) for o in O]; print('wmed w',w,'days',days,np.round(r,2),'mean %.2f'%np.mean(r))
