exec(open('/home/claude/w/seg3.py').read().split("if __name__")[0])
import pickle
def kf(o_list,n): 
    s=np.concatenate([SIG[o] for o in o_list]); return np.digitize(s,[0.25,0.45,0.7,1.0] if n==5 else [0.35,0.7])
pm1728={'NCR':np.load(R+'native_causal_refine_20261117/selected_predictions.npz')['prediction_1728'],
 'GPU1':ta['1728_GPU1'],'R70':ta['1728_R70'],'V12':ta['1728_V12'],
 'FOURCORE':np.load(R+'four_core_aggressive_20261112/predictions.npz')['1728_candidate'],
 'M100K':pp['MASKED100K_SPECIALIST_1728'],'BALNAT':pp['BALANCED_NATIVE_1728']}
# sanity: 1728 arrays equal official CSVs
chk={'V12':'grid273_R70_R8_BUDGET_FUSION_V12','M100K':'grid273_MASKED100K_SPECIALIST_20261114','FOURCORE':'grid273_FOUR_CORE_AGGRESSIVE_20261112','NCR':'grid273_NATIVE_CAUSAL_REFINED_1728_20261117'}
for k,v in chk.items(): print('check',k,np.abs(pm1728[k]-load(files[v])).max())
def get(b,o): return pm1728[b] if o==1728 else src[b][0](o)
def gmean(ps): return np.exp(np.mean([np.log(np.maximum(p,1)) for p in ps],0))
def seg_pred(b,T,n,tr,te):
    P=np.concatenate([get(b,o) for o in tr]); Yv=np.concatenate([Y[o:o+289] for o in tr])
    fb=fit2(P,Yv,np.zeros(P.shape,int),T); fb=[fb.get((0,i),(1,1)) for i in range(len(EDGES)-1)]
    par=fit2(P,Yv,kf(tr,n),T)
    return apply2(get(b,te),kf([te],n),T,par,fb)
CFG={1e4:(5,[['V12'],['V12','FOURCORE'],['V12','FOURCORE','NCR'],['V12','FOURCORE','NCR','M100K']]),
     1e5:(3,[['M100K'],['M100K','V12'],['M100K','V12','FOURCORE'],['M100K','FOURCORE']])}
for T,(n,combos) in CFG.items():
    cache={}
    for te in O:
        tr=[o for o in O if o!=te]
        for b in set(sum(combos,[])): cache[(b,te)]=seg_pred(b,T,n,tr,te)
    for c in combos:
        r=[mm(gmean([cache[(b,te)] for b in c]),Y[te:te+289],T) for te in O]
        print(int(T),c,np.round(r,3),'%.3f'%np.mean(r))
