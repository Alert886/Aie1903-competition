import json
import numpy as np
from common import P,EVAL,H,G,load
NAME='expanded_protected_mask100k'


def rows(y,p):
    e=abs(p-y);m0=y>0;m4=y>=1e4;m5=y>=1e5;r=np.divide(e,y,out=np.zeros_like(e),where=m0)
    return np.stack([e.sum(1),(e*e).sum(1),r.sum(1),(r*m4).sum(1),(r*m5).sum(1),np.full(H,G),m0.sum(1),m4.sum(1),m5.sum(1)],-1)


def metric(s):return np.stack([s[:,0]/s[:,5],np.sqrt(s[:,1]/s[:,5]),100*s[:,2]/s[:,6],100*s[:,3]/s[:,7],100*s[:,4]/s[:,8]],-1)


def main():
    _,y,team,native,balanced=load();pred=np.load(P/'protected_mask_predictions.npz');rng=np.random.default_rng(1903);reps=5000;sums={k:np.zeros((reps,9)) for k in ['balanced','gpu1','candidate']}
    for o in EVAL:
        yt=y[o-290:o-290+H];ix=((rng.integers(0,H,size=(reps,25))[:,:,None]+np.arange(12))%H).reshape(reps,-1)[:,:H]
        for k,v in [('balanced',balanced[f'p_{o}']),('gpu1',team[f'{o}_GPU1']),('candidate',pred[f'{NAME}_{o}'])]:sums[k]+=rows(yt,v)[ix].sum(1)
    cm=metric(sums['candidate']);out={}
    for k in ['balanced','gpu1']:
        gain=100*(1-cm/metric(sums[k]));out[k]={'gain_pct_interval95':np.quantile(gain,[.025,.975],axis=0).tolist(),'all_five_positive_fraction':float(np.mean(np.all(gain>0,axis=1)))}
    out['method']='Paired circular60min blocks,273grids kept together,each of3 dates separately resampled,5000replicates seed1903; zero actuals excluded only from ordinaryMAPE denominator.'
    out['limitation']='Reused dates; does not correct adaptive model selection or create new independent weekends. Fraction is not official success probability.'
    (P/'uncertainty.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))


if __name__=='__main__':main()
