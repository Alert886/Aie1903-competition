exec(open('m1med.py').read().split("print('mean sigma")[0])
def gate(Bo,hi,soft=0.15): return 1/(1+np.exp((L(Bo)-np.log(hi))/soft))
rows=[]
for hi in [3e5,5e5,7e5,1e6]:
  for p in [1,2]:
    for lam in [0.1,0.15,0.2,0.3]:
        I=np.array([(1-met(B[o]*np.exp(-lam*S[o]**(2*p)/ (np.mean(S[o]**(2*p))/np.mean(S[o]**2)) *gate(B[o],hi)),YY[o])/REF[o])*100 for o in O])
        rows.append((hi,p,lam,I.mean(0),I.min(0)))
for hi,p,lam,m,w in rows:
    if w[0]>-0.05: print('gate<%.0e pow%d lam %.2f mean %s worst %s'%(hi,p,lam,np.round(m,3),np.round(w,3)))
