import numpy as np
from research.common import metrics,decision

def transform(f,l,mode,weight):
    if mode=='arithmetic':return (1-weight)*f+weight*l
    d=np.log1p(l)-np.log1p(f)
    if mode=='level_log_ratio':d=np.broadcast_to(d.mean(0,keepdims=True),d.shape).copy()
    elif 'shape' in mode:
        d=d-d.mean(0,keepdims=True)
        if mode.startswith('smooth'):
            width=int(mode.split('_')[0][6:]);r=width//2
            padded=np.pad(d,((r,r),(0,0)),mode='edge')
            sums=np.concatenate([np.zeros((1,d.shape[1])),padded.cumsum(0)])
            d=(sums[width:]-sums[:-width])/width
        d=d-d.mean(0,keepdims=True)
    return np.maximum(np.expm1(np.log1p(f)+weight*np.clip(d,-np.log(1.5),np.log(1.5))),0.)

def evaluate(data,foundation,lstm,mode,weight,origins):
    folds=[]
    for o in origins:
        y=data.values[o:o+289];ref=metrics(y,foundation[o]);score=metrics(y,transform(foundation[o],lstm[o],mode,weight))
        folds.append({'origin':o,'scores':score,'reference':ref,**decision(score,ref)})
    return {'mode':mode,'weight':weight,'folds':folds,'strict_pass':all(f['passes'] for f in folds),
        'worst_origin_ratio':max(f['relative_mean'] for f in folds),'mean_ratio':float(np.mean([f['relative_mean'] for f in folds]))}

def rank_key(r):return (not r['strict_pass'],r['worst_origin_ratio'],r['mean_ratio'],r['weight'])
