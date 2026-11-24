exec(open('m1med.py').read().split("S={o:sig(o)")[0])
import pandas as pd
O2=O
S={o:sig(o) for o in O}; B={o:FX[f'oof_{o}'] for o in O}; YY={o:Y[o:o+289] for o in O}; REF={o:met(B[o],YY[o]) for o in O}
for lam in [0.25,0.3]:
    I=np.array([(1-met(B[o]*np.exp(-lam*S[o]**2*(B[o]<1e6)),YY[o])/REF[o])*100 for o in O]); print('val lam',lam,'mean',np.round(I.mean(0),3),'worst',np.round(I.min(0),3))
s1728=sig(1728); print('sigma^2 test mean %.4f vs val %.4f'%(np.mean(s1728**2),np.mean([np.mean(S[o]**2) for o in O])))
c12=pd.read_csv('/home/claude/out/cell30_CAND12_XCOVLINE_T175_20261124.csv'); cols=c12.columns[1:]; P=c12[cols].to_numpy(float)
lam=0.3; Pn=P*np.exp(-lam*s1728**2*(P<1e6))
r=Pn/P; print('ratio q05 %.3f q50 %.3f min %.3f; pts changed %.2f'%(np.quantile(r,.05),np.median(r),r.min(),(r<0.9999).mean()))
o=c12.copy(); o[cols]=Pn; o.to_csv('/home/claude/out/cell30_CAND13_M1MEDIAN_SIG030_20261125.csv',index=False); print('saved')
for cap in [0.7,0.8]:
    I=np.array([(1-met(B[o]*np.maximum(np.exp(-0.3*S[o]**2*(B[o]<1e6)),cap),YY[o])/REF[o])*100 for o in O]); print('val lam0.3 cap',cap,'mean',np.round(I.mean(0),3),'worst',np.round(I.min(0),3))
Pn=P*np.maximum(np.exp(-0.3*s1728**2*(P<1e6)),0.7); o=c12.copy(); o[cols]=Pn; o.to_csv('/home/claude/out/cell30_CAND13_M1MEDIAN_SIG030_20261125.csv',index=False)
print('final file: ratio q05 %.3f min %.3f mean %.4f'%(np.quantile(Pn/P,.05),(Pn/P).min(),(Pn/P).mean()))
