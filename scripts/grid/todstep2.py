import numpy as np, pandas as pd
exec(open('/home/claude/w/todstep.py').read().split("for nm,m in")[0])
blocks={'N0006':hr<6,'M0612':(hr>=6)&(hr<12),'A1218':(hr>=12)&(hr<18),'E1824':hr>=18,'DAY0618':(hr>=6)&(hr<18),'NIGHT1806':(hr>=18)|(hr<6)}
for nm,m in blocks.items():
    for st in [0.1,-0.1]:
        Pn=G9*np.exp(st*Rh*m); r,rel=rmest(Pn)
        print('%-9s %+.1f RMSE proj %.0f (G9 554520) resid %.2f'%(nm,st,r,rel))
print('mean Rh by block (grid-weighted by G9):',{nm:round(float((Rh*G9)[m].sum()/G9[m].sum()),3) for nm,m in blocks.items()})
for nm,key in [('GPROBE_DAY0618_STEP010','DAY0618'),('GPROBE_NIGHT1806_STEP010','NIGHT1806')]:
    m=blocks[key]; Pn=G9*np.exp(0.1*Rh*m); o=tmpl.copy(); o[cols]=Pn
    fn=f'/home/claude/out/grid273_{nm}_20261124.csv'; o.to_csv(fn,index=False)
    c=pd.read_csv(fn); print(fn, c.shape, np.isfinite(c.iloc[:,1:].to_numpy()).all(), 'changed rows',int(m[:,0].sum()))
for nm,key,st in [('GPROBE_DAY0618_STEP020','DAY0618',0.2),('GPROBE_NIGHT1806_STEPM010','NIGHT1806',-0.1)]:
    m=blocks[key]; Pn=G9*np.exp(st*Rh*m); o=tmpl.copy(); o[cols]=Pn
    fn=f'/home/claude/out/grid273_{nm}_20261125.csv'; o.to_csv(fn,index=False); print(fn, np.isfinite(Pn).all())
