import numpy as np
exec(open('/home/claude/w/hull2.py').read().split("if __name__")[0])
P['GCAND7']=load('/home/claude/new/grid273_GCAND7_SATSHAPE_FLAT010_HALFBIG_20261121.csv'); GOFF['GCAND7']=[127761.3756,554774.1113,361.8163,47.7785,40.9920]
a,b=P['GCAND6'],P['GCAND7']; ma,mb=GOFF['GCAND6'][1]**2,GOFF['GCAND7'][1]**2; Dd=np.mean((b-a)**2)
# mse(t) along a + t(b-a): exact quadratic
lin=(mb-ma-Dd)   # = 2<e_a,b-a>
R84=np.array(GOFF['grid273_R84_R70_ANCHORED_EIGHT_PHASE_HYBRID'])
s6,s7=np.array(GOFF['GCAND6']),np.array(GOFF['GCAND7'])
print('GCAND7 vs R84 %',np.round((1-s7/R84)*100,3))
for t in [1,1.5,2,2.5,3,4]:
    r=np.sqrt(ma+lin*t+Dd*t*t); lb=s6+t*(s7-s6)   # convex => true score >= linear extrapolation (lower bound = best case)
    print('t=%.1f (weekend k=%.2f) exact RMSE %.0f | best-case (linear extrap) MAE %.0f MAPE %.2f M4 %.3f M5 %.3f'%(t,0.1*t,r,lb[0],lb[2],lb[3],lb[4]))
