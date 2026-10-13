"""Current-reference access and general-fold analytical five-metric scoring."""
from pathlib import Path
import os,sys,functools
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
import numpy as np
ROOT=Path(__file__).resolve().parent;PARENT=ROOT.parent
sys.path.insert(0,str(PARENT/'accuracy_shape_next'))
import shape as previous
b=previous.b
DEV=[720,864,1008];CONF=[576,1152,1439];ALL=sorted(DEV+CONF);SEEDS=['mean','42','1903','2026']
BASE='accuracy_shape_next/runs/joint_final/all_g5_weakest'
read,write,sha,Data,metrics,METRICS=b.read,b.write,b.sha,b.Data,b.metrics,b.METRICS

@functools.lru_cache(maxsize=7)
def current(o):
    item=next(x for x in read(PARENT/'accuracy_shape_next/audit_packet.json')['candidates'] if x['name']=='joint_all_g5_weakest')
    info=item['predictions'][str(o)];p=PARENT/info['path'];assert sha(p)==info['sha256']
    a=np.load(p,allow_pickle=False);assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all();return a

def report(predictions,origins):
    data=Data();rows=[]
    for o in origins:
        y=data.values[o:o+289];p=predictions[o]
        assert p.shape==y.shape and np.isfinite(p).all() and (p>=0).all()
        m=metrics(y,p);r=metrics(y,current(o));ratio=np.array([m[k]/r[k] for k in METRICS])
        rows.append({'origin':o,'metrics':m,'reference_metrics':r,'ratios':ratio.tolist(),'mean_gain_percent':float(100*(1-ratio.mean()))})
    ratios=np.array([r['ratios'] for r in rows]);mean=ratios.mean(0)
    result={'folds':rows,'mean_gain_percent':float(100*(1-ratios.mean())),
            'metric_gain_percent':dict(zip(METRICS,(100*(1-mean)).tolist())),
            'mean_metric_wins':int((mean<1-1e-8).sum()),'improved_origins':int((ratios.mean(1)<1).sum()),
            'weakest_mean_gain_percent':float(100*(1-mean.max())),
            'worst_single_deterioration_percent':float(max(0,100*(ratios.max()-1))),
            'worst_fold_gain_percent':float(100*(1-ratios.mean(1).max()))}
    result['eligible']=result['mean_gain_percent']>1e-6 and result['improved_origins']>len(origins)/2 and result['worst_single_deterioration_percent']<=2
    result['preferred_five']=result['eligible'] and result['mean_metric_wins']==5
    result['fallback_four']=result['eligible'] and result['mean_metric_wins']>=4
    return result

class Scores:
    def __init__(self,y,base,deltas,reference):
        f=len(y);self.y=y.reshape(f,-1)/1e6;self.base=base.reshape(f,-1)/1e6
        self.d=deltas.reshape(f,-1,deltas.shape[-1])/1e6;self.ref=reference.copy();self.ref[:,:2]/=1e6
        self.f=f;self.n=self.y.shape[1];self.w=np.zeros((f,4,self.n))
        self.w[:,0]=1/self.n;self.w[:,1]=100/self.y/self.n
        for i in range(f):
            for j,threshold in enumerate([.3,1.]):
                mask=self.y[i]>=threshold;assert mask.any();self.w[i,2+j,mask]=100/self.y[i,mask]/mask.sum()
        self.cache=None
    def __call__(self,x):
        if self.cache is not None and np.array_equal(x,self.cache[0]):return self.cache[1]
        error=self.base+self.d@x-self.y;absolute=np.abs(error);sign=np.sign(error)
        rmse=np.sqrt(np.mean(error**2,1));vals=np.einsum('fmn,fn->fm',self.w,absolute)
        grad=np.stack([(self.w[i]*sign[i])@self.d[i] for i in range(self.f)])
        rg=np.stack([(error[i]@self.d[i])/self.n/max(rmse[i],1e-20) for i in range(self.f)])
        values=np.column_stack([vals[:,0],rmse,vals[:,1:]])/self.ref
        gradient=np.concatenate([grad[:,:1],rg[:,None],grad[:,1:]],1)/self.ref[...,None]
        self.cache=(x.copy(),(values,gradient));return values,gradient
