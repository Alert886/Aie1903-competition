"""Causal per-grid shrinkage calibration; includes checkpoint-stage controls."""
from round09_gate import load as reference,ORIGINS,ALL
from common import *
import itertools

OUT=ROOT.parent/'round10_20261102'
def weighted_median(v,w):
    order=np.argsort(v,axis=0);vv=np.take_along_axis(v,order,0);ww=np.take_along_axis(w,order,0)
    idx=(ww.cumsum(0)<ww.sum(0)[None]/2).sum(0).clip(0,len(v)-1)
    r=vv[idx,np.arange(v.shape[1])];r[ww.sum(0)==0]=1.;return r

def alpha_at(d,o,mode,prior,ess):
    ys=[];ps=[];times=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);ys.append(d.values[s:s+n]);times.extend(range(s,s+n))
        if mode=='same_schedule':p=reference(s)['m']
        else:
            step=250 if o<1008 else 1500
            p=np.load(ROOT.parent/f'round09_20261102/cache/round08_mape_20261102/lstm/mape_direct/s42/{s}/prediction{step}.npy')
        ps.append(p[:n])
    if not ps:return np.ones(273),dict(last_fit_label=None)
    y=np.concatenate(ys);p=np.concatenate(ps).clip(1);tt=np.array(times)
    _,idx,count=np.unique(tt,return_inverse=True,return_counts=True)
    w=np.where(y>0,p/np.maximum(y,1),0)/count[idx,None]
    ratio=y/p;raw=weighted_median(ratio,w).clip(.25,4)
    support=w.sum(0)**2/np.maximum((w*w).sum(0),1e-12) if ess else ((y>0)/count[idx,None]).sum(0)
    shrink=support/(support+prior);alpha=np.exp(shrink*np.log(raw));assert max(times)<o
    return alpha,dict(last_fit_label=max(times),raw=raw.tolist(),effective_support=support.tolist(),alpha=alpha.tolist())

def main():
    d=Data();refs={o:reference(o) for o in ALL};results=[];base=[evaluate(d,o,refs[o]['m']) for o in ORIGINS]
    configs=[dict(mode='floor',prior=0,ess=False)]+[dict(mode=m,prior=p,ess=e) for m,p,e in itertools.product(['same_schedule','matched_stage42'],[16,64,256],[False,True])]
    for cfg in configs:
        name='floor1' if cfg['mode']=='floor' else f"{cfg['mode']}_prior{cfg['prior']}_ess{cfg['ess']}"
        folder=OUT/'calibration'/name;folder.mkdir(parents=True,exist_ok=True);scores=[];records=[]
        for o in ALL:
            alpha,info=(np.ones(273),dict(last_fit_label=None)) if cfg['mode']=='floor' else alpha_at(d,o,**cfg)
            p=(refs[o]['m'].clip(1)*alpha[None]).clip(1);np.save(folder/f'prediction_{o}.npy',p)
            records.append(dict(origin=o,**info))
            if o<1728:scores.append(evaluate(d,o,p))
        c=compare(scores,base);mape=np.array([s['MAPE'] for s in scores]);ratio=mape/np.array([s['MAPE'] for s in base])
        row=dict(name=name,config=cfg,mean_mape=float(mape.mean()),mape_relative_gain=float(100*(1-ratio.mean())),mape_fold_wins=int((ratio<1).sum()),comparison=c,scores=scores)
        write(folder/'result.json',dict(**row,records=records));results.append(row);print('CALIBRATE10',name,row['mean_mape'],row['mape_relative_gain'],row['mape_fold_wins'],flush=True)
    write(OUT/'calibration_summary.json',dict(rows=results,best=min(results,key=lambda r:r['mean_mape']),exposed_history=True))

if __name__=='__main__':main()
