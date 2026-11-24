exec(open('/home/claude/w/final.py').read().split("CFG={")[0])
import pandas as pd, itertools, pickle
PS=np.load('pseudoR84.npy'); src['R84']=(lambda o:PS[O.index(o)],None)
pm1728['R84']=pd.read_csv('grid273_GCAND2_R84_CVSTABLE_MIX_20261120.csv').iloc[:,1:].to_numpy(float)
for k in ['V2','V5','AGGCORE']: pm1728[k]=ta['1728_'+k] if ('1728_'+k) in ta.files else None
BASES=['V12','FOURCORE','M100K','R84','GPU1','NCR','R70','BALNAT','V2','V5','AGGCORE']
out={}
for T,n in [(1e4,5),(1e5,3)]:
    cache={}
    for te in O:
        tr=[o for o in O if o!=te]
        for b in BASES:
            try: cache[(b,te)]=seg_pred(b,T,n,tr,te)
            except Exception as e: pass
    bs=sorted(set(b for b,_ in cache))
    res=[]
    for r_ in range(1,5):
        for c in itertools.combinations(bs,r_):
            sc=[mm(gmean([cache[(b,te)] for b in c]),Y[te:te+289],T) for te in O]; res.append((np.mean(sc),c,np.round(sc,3)))
    res.sort(key=lambda z:z[0]); print(int(T)); [print('  %.3f'%a,c,s) for a,c,s in res[:8]]
    out[T]=cache
pickle.dump(out,open('seg6_cache.pkl','wb'))
