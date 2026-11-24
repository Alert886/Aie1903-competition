exec(open('recon.py').read().split("res=[]")[0])
res=[]
for lam in [0.1,0.15,0.2,0.3]:
  for h in [6,24]:
    for cap in [5e5,2e6,1e9]:
      I=[]
      for o in O:
        G,lr=pre[o]; k=np.clip(smooth(lr,h),-0.3,0.3)*lam; f=np.exp(k[:,cell_of]); f=np.where(G<cap,f,1.0); Gn=G*f; I.append((1-gmet(Gn,Yg[o:o+289])/REF[o])*100)
      I=np.array(I); res.append((min(I.mean(0).min(),I.min(0).min()),lam,h,cap,I.mean(0),I.min(0)))
res.sort(key=lambda z:-z[0])
for r in res[:10]: print('lam %.2f h %2d cap %.0e  mean%% %s  worst %s'%(r[1],r[2],r[3],np.round(r[4],3),np.round(r[5],3)))
