exec(open('m1med.py').read().split("print('mean sigma")[0])
c12=np.array([415596.8520,859539.3218,32.9365,29.8876,25.6382]); c13=np.array([416141.2727,862616.4444,31.8277,29.9127,25.8893])
print('official change %% (positive=better):',np.round((1-c13/c12)*100,3))
def f(o,ll,lm,cap=0.7):
    Bo=B[o]; lam=np.where(Bo<3e5,ll,np.where(Bo<1e6,lm,0.0)); return Bo*np.maximum(np.exp(-lam*S[o]**2),cap)
def g(ll,lm): I=np.array([(1-met(f(o,ll,lm),YY[o])/REF[o])*100 for o in O]); return I.mean(0),I.min(0)
print('val both 0.3:',np.round(g(0.3,0.3)[0],3))
print('val low only 0.3:',np.round(g(0.3,0)[0],3),' mid only 0.3:',np.round(g(0,0.3)[0],3))
for ll in [0.3,0.45,0.6,0.8]:
    for lm in [0,0.1,0.2]:
        m,w=g(ll,lm); print('low %.2f mid %.2f  mean %s worst %s'%(ll,lm,np.round(m,3),np.round(w,3)))
