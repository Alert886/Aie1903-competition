exec(open('/home/claude/w/final.py').read().split("CFG={")[0])
import pandas as pd
PS=np.load('pseudoR84.npy')
pm1728['R84']=pd.read_csv('grid273_GCAND2_R84_CVSTABLE_MIX_20261120.csv').iloc[:,1:].to_numpy(float)
src['R84']=(lambda o:PS[O.index(o)],None)
for b in ['V12','FOURCORE','M100K','R84','GPU1','NCR']: print(b,'pooled val',np.round(pooled(src[b][0]),3))
CFG={1e4:(5,[['V12','FOURCORE'],['R84'],['R84','FOURCORE'],['R84','V12','FOURCORE'],['R84','FOURCORE','NCR']]),
     1e5:(3,[['M100K','V12'],['R84'],['M100K','R84'],['M100K','R84','V12'],['M100K','R84','FOURCORE']])}
for T,(n,combos) in CFG.items():
    cache={}
    for te in O:
        tr=[o for o in O if o!=te]
        for b in set(sum(combos,[])): cache[(b,te)]=seg_pred(b,T,n,tr,te)
    for c in combos:
        r=[mm(gmean([cache[(b,te)] for b in c]),Y[te:te+289],T) for te in O]
        print(int(T),c,np.round(r,3),'%.3f'%np.mean(r))
