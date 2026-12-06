"""Grid from Cell (bold round): Chronos-2 per grid.
  g_c2  : covariates clock + weekend only (reference)
  g_cx  : + parent-cell actual history (past) and parent-cell forecast (future: Clean7 oof at validation, CAND10 at 1728)
  g_cxr : g_cx with reordered context at 1728 (Mon..Fri, bridge, Sunday, then the Saturday target)"""
import glob, time, numpy as np, pandas as pd
from chronos import Chronos2Pipeline
W='/ai/aie1903/work/cl_opt/'; H=289; QL=[0.3,0.4,0.5,0.6,0.7]
dc=pd.read_csv('/ai/aie1903/work/cell30_deep_upgrade_20261119/cell_30_train.csv'); Yc=dc.iloc[:,1:].to_numpy(np.float32)
Yg=pd.read_csv(glob.glob('/ai/aie1903/work/**/grid_train.csv',recursive=True)[0]).iloc[:,1:].to_numpy(np.float32)
Mx=np.load(W+'Mx.npy'); par=Mx.argmax(1)
C7=np.load(W+'clean7_oof.npy'); C10=pd.read_csv(W+'cand10.csv').iloc[:,1:].to_numpy(np.float32)
CF={861:C7[0],1150:C7[1],1439:C7[2],1728:C10}
T=Yc.shape[0]; ts=pd.date_range(pd.to_datetime(dc.iloc[0,0]),periods=T+H,freq='5min'); wk=(ts.dayofweek>=5).astype(np.float32)
ph=(ts.hour*60+ts.minute).to_numpy()/1440*2*np.pi; cs=np.sin(ph).astype(np.float32); cc=np.cos(ph).astype(np.float32)
c2=Chronos2Pipeline.from_pretrained('/ai/aie1903/models/chronos2',device_map='cuda')
def run(ins):
    q,m=c2.predict_quantiles(ins,prediction_length=H,quantile_levels=QL,batch_size=32)
    return np.stack([qq[0].float().cpu().numpy() for qq in q],1)
def g_model(o,cov):
    ins=[]
    for g in range(273):
        pc={'wk':wk[:o],'cs':cs[:o],'cc':cc[:o]}; fc={'wk':wk[o:o+H],'cs':cs[o:o+H],'cc':cc[o:o+H]}
        if cov: pc['C']=Yc[:o,par[g]]; fc['C']=CF[o][:,par[g]]
        ins.append({'target':Yg[:o,g],'past_covariates':pc,'future_covariates':fc})
    return run(ins)
out={}; t0=time.time()
def rep(name,o):
    p=out[f'{name}_{o}'][:,:,2]; y=Yg[o:o+H]; e=np.abs(p-y); m4=y>=1e4; m5=y>=1e5; pos=y>0
    print(name,o,'MAE %.0f RMSE %.0f MAPE %.1f M4 %.2f M5 %.2f'%(e.mean(),np.sqrt((e**2).mean()),100*(e[pos]/y[pos]).mean(),100*(e[m4]/y[m4]).mean(),100*(e[m5]/y[m5]).mean()),flush=True)
for o in (861,1150,1439,1728):
    for name,cov in [('g_c2',False),('g_cx',True)]:
        out[f'{name}_{o}']=g_model(o,cov)
        if o<1728: rep(name,o)
def bridge(A): return np.stack([A[[290+286+288*d for d in range(4)]].mean(0),A[[290+287+288*d for d in range(4)]].mean(0)])
Ygr=np.r_[Yg[290:1728],bridge(Yg),Yg[2:290]]; Ycr=np.r_[Yc[290:1728],bridge(Yc),Yc[2:290]]
wkr=np.r_[np.zeros(1440,np.float32),np.ones(288,np.float32)]; csr=np.r_[cs[290:1730],cs[2:290]]; ccr=np.r_[cc[290:1730],cc[2:290]]
ins=[]
for g in range(273):
    pc={'wk':wkr,'cs':csr,'cc':ccr,'C':Ycr[:,par[g]]}; fc={'wk':np.ones(H,np.float32),'cs':cs[1728+2:1728+2+H] if len(cs)>=1728+2+H else np.r_[cs[1730:],cs[-2:]],'cc':np.r_[cc[1730:],cc[-2:]],'C':np.r_[C10[2:,par[g]],C10[-2:,par[g]]]}
    fc['cs']=np.r_[cs[1730:],cs[-2:]]
    ins.append({'target':Ygr[:,g],'past_covariates':pc,'future_covariates':fc})
sat=run(ins); re=out['g_cx_1728'].copy(); re[2:]=sat[:287]; out['g_cxr_1728']=re
np.savez_compressed(W+'gxcov.npz',**out); print('saved',round(time.time()-t0),flush=True)
