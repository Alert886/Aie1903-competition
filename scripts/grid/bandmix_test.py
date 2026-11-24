import numpy as np, pandas as pd
exec(open('/home/claude/w/ghull9.py').read().split("print(len(names)")[0])
ld=lambda f:pd.read_csv(f).iloc[:,1:].to_numpy(float)
G9=P['GCAND9']; G2=ld('grid273_GCAND2_R84_CVSTABLE_MIX_20261120.csv')
R_='/mnt/user-data/uploads/AIE1903/数据竞赛/track_grid273/rounds/'
E={'FOURCORE':P['grid273_FOUR_CORE_AGGRESSIVE_20261112'] if 'grid273_FOUR_CORE_AGGRESSIVE_20261112' in P else None,
   'V12':P['grid273_R70_R8_BUDGET_FUSION_V12'],'NCR':P['grid273_NATIVE_CAUSAL_REFINED_1728_20261117']}
if E['FOURCORE'] is None: E['FOURCORE']=np.load(R_+'four_core_aggressive_20261112/predictions.npz')['1728_candidate']
Wm=np.load('bandmix_W.npy'); EX=['FOURCORE','V12','NCR']
PPg={k:P[k] for k in GOFF}; anchor='GCAND9'; pa=PPg[anchor].ravel(); ks=[k for k in PPg if k!=anchor]
for k in ['grid273_FOUR_CORE_AGGRESSIVE_20261112']:
    pass
A=np.stack([PPg[k].ravel()-pa for k in ks],1); ma=GOFF[anchor][1]**2
inner=np.array([(GOFF[k][1]**2-ma-np.mean((PPg[k].ravel()-pa)**2))/2 for k in ks])
def rmest(c):
    d=c.ravel()-pa; coef,*_=np.linalg.lstsq(A,d,rcond=None); rel=np.linalg.norm(A@coef-d)/max(np.linalg.norm(d),1e-9); return np.sqrt(ma+2*coef@inner+np.mean(d**2)),rel
print('have FOURCORE scored in span?', 'grid273_FOUR_CORE_AGGRESSIVE_20261112' in PPg, [k for k in PPg][:30])
for basez in ['G9','G2']:
  Z=np.digitize(G9 if basez=='G9' else G2,[1e3,1e4,1e5,1e6])
  for s in [1.0,0.5]:
    Pn=G9.copy()
    for i,e in enumerate(EX): Pn=Pn+s*Wm[i][Z]*(E[e]-G2)
    Pn=np.maximum(Pn,1.0); r,rel=rmest(Pn)
    print('band by %s scale %.1f: RMSE proj %.0f (G9 %.0f) resid %.2f | median ratio %.4f q05 %.3f q95 %.3f'%(basez,s,r,GOFF['GCAND9'][1],rel,np.median(Pn/G9),np.quantile(Pn/G9,.05),np.quantile(Pn/G9,.95)))
print('--- restricted variants')
Z=np.digitize(G9,[1e3,1e4,1e5,1e6])
for zs,s in [((2,3),1.0),((2,3),0.5),((2,),1.0),((3,),1.0),((1,2,3),1.0)]:
    Pn=G9.copy()
    for i,e in enumerate(EX):
        w=np.array([Wm[i][z] if z in zs else 0 for z in range(5)])*s; Pn=Pn+w[Z]*(E[e]-G2)
    Pn=np.maximum(Pn,1.0); r,rel=rmest(Pn); print('bands',zs,'scale',s,'RMSE proj %.0f resid %.2f'%(r,rel))
