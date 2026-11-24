exec(open('m1taper.py').read().split("rows=[]")[0])
import pandas as pd
s1728=sig(1728)
c12=pd.read_csv('/home/claude/out/cell30_CAND12_XCOVLINE_T175_20261124.csv'); cols=c12.columns[1:]; P=c12[cols].to_numpy(float)
x=np.clip((np.log(1e6)-L(P))/(np.log(1e6)-np.log(7e5)),0,1); lam=np.where(P<3e5,0.3,0.4*x); lam=np.where(P>=1e6,0,lam)
Pn=P*np.maximum(np.exp(-lam*s1728**2),0.7)
c13=pd.read_csv('/home/claude/out/cell30_CAND13_M1MEDIAN_SIG030_20261125.csv')[cols].to_numpy(float)
print('vs CAND12 mean ratio %.4f ; vs CAND13 mean ratio %.4f'%((Pn/P).mean(),(Pn/c13).mean()))
o=c12.copy(); o[cols]=Pn; o.to_csv('/home/claude/out/cell30_CAND14_M1MEDIAN_TAPER_20261125.csv',index=False); print('saved')
