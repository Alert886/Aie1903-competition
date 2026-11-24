exec(open('recon.py').read().split("res=[]")[0])
for dm in ['none','global','cell']:
  for lam,h in [(0.1,24),(0.1,6),(0.2,6),(0.2,24)]:
    I=[]
    for o in O:
      G,lr=pre[o]; lr=lr if dm=='none' else (lr-lr.mean() if dm=='global' else lr-lr.mean(0,keepdims=True))
      k=np.clip(smooth(lr,h),-0.3,0.3)*lam; Gn=G*np.exp(k[:,cell_of]); I.append((1-gmet(Gn,Yg[o:o+289])/REF[o])*100)
    I=np.array(I); print(dm,'lam %.1f h %2d mean%% %s worst %s'%(lam,h,np.round(I.mean(0),3),np.round(I.min(0),3)))
