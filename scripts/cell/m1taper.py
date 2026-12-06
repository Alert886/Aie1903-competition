exec(open('m1band.py').read().split("print('val both")[0])
def ft(o,ll,lm,a,cap=0.7):
    Bo=B[o]; x=np.clip((np.log(1e6)-L(Bo))/(np.log(1e6)-np.log(a)),0,1)  # 1 below a, ->0 at 1e6
    lam=np.where(Bo<3e5,ll,lm*x); lam=np.where(Bo>=1e6,0,lam); return Bo*np.maximum(np.exp(-lam*S[o]**2),cap)
rows=[]
for ll in [0,0.15,0.3]:
  for lm in [0.3,0.4,0.5,0.6]:
    for a in [3e5,5e5,7e5]:
        I=np.array([(1-met(ft(o,ll,lm,a),YY[o])/REF[o])*100 for o in O]); rows.append((ll,lm,a,I.mean(0),I.min(0)))
ref=[r for r in rows]
print('CAND13-equivalent val: [-0.066 -0.283 3.163 0.476 -1.234]')
for ll,lm,a,m,w in sorted(rows,key=lambda r:-(r[3][2]+2*r[3][4]+3*r[3][0])):
    if m[2]>2.6: print('low %.2f mid %.2f taper-from %.0e mean %s worst %s'%(ll,lm,a,np.round(m,3),np.round(w,3)))
