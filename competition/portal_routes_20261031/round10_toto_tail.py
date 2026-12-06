"""Toto positive-tail MAPE decisions from a support-aware distribution fit.

Fits lognormal shape to existing quantiles, then computes the median under
1/y reweighting, conditional on y>=1. No new foundation model or labels.
The distributional assumption and positive support are experimental.
"""
from round09_gate import load,ORIGINS,ALL
from common import *
from scipy.special import ndtri,ndtri_exp,log_ndtr
import itertools

OUT=ROOT.parent/'round10_20261102'

def parameters(q,mode):
    if mode=='central':
        mu=np.log(q[4].clip(1));sd=(np.log(q[6].clip(1))-np.log(q[2].clip(1)))/(ndtri(.7)-ndtri(.3))
    else:
        levels=np.arange(1,10)[:,None,None]/10
        zero=np.max(np.where(q<=0,levels,0),axis=0)
        positive=q>0;rank=((levels-zero[None])/(1-zero[None])).clip(.001,.999)
        x=ndtri(rank);y=np.log(q.clip(1));n=positive.sum(0).clip(1)
        xm=(x*positive).sum(0)/n;ym=(y*positive).sum(0)/n
        cov=(((x-xm)*(y-ym))*positive).sum(0);var=((x-xm)**2*positive).sum(0)
        sd=np.divide(cov,var,out=np.ones_like(cov),where=var>1e-6);mu=ym-sd*xm
        mu=np.where(n<2,np.log(q[-1].clip(1)),mu)
    return mu,sd.clip(.05,5)

def decide(mu,sd,scale,bias):
    sigma=(sd*scale).clip(.025,8);shift=mu+bias-sigma*sigma
    # Lower-truncated normal with location mu-sigma^2 is the inverse-y tilted
    # log-density. Its conditional median is the MAPE-optimal point.
    z=shift-sigma*ndtri_exp(log_ndtr(shift/sigma)-np.log(2))
    return np.exp(z.clip(0,23))

def main():
    d=Data();aa={o:load(o) for o in ALL};refs=[evaluate(d,o,aa[o]['m']) for o in ORIGINS];rows=[];all_predictions={}
    for mode,scale,bias in itertools.product(['central','positive_fit'],[.5,.75,1,1.25,1.5,2],[-.25,0,.25]):
        ps={o:decide(*parameters(aa[o]['q'],mode),scale,bias) for o in ALL}
        scores=[evaluate(d,o,ps[o]) for o in ORIGINS];c=compare(scores,refs)
        name=f'{mode}_s{scale}_b{bias}';all_predictions[name]=ps
        rows.append(dict(name=name,config=dict(mode=mode,scale=scale,bias=bias),mean_mape=float(np.mean([s['MAPE'] for s in scores])),comparison=c,scores=scores))
    best=min(rows,key=lambda r:r['mean_mape']);folder=OUT/'toto_tail';folder.mkdir(exist_ok=True)
    for o,p in all_predictions[best['name']].items():np.save(folder/f'best_{o}.npy',p)
    blends=[]
    for alpha in [.25,.5,.75]:
        for space in ['linear','log']:
            ps={}
            for o in ALL:
                b=aa[o]['m'].clip(1);t=all_predictions[best['name']][o]
                ps[o]=(1-alpha)*b+alpha*t if space=='linear' else np.exp((1-alpha)*np.log(b)+alpha*np.log(t))
            scores=[evaluate(d,o,ps[o]) for o in ORIGINS];c=compare(scores,refs);name=f'{space}_{alpha}'
            target=folder/name;target.mkdir(exist_ok=True)
            for o,p in ps.items():np.save(target/f'prediction_{o}.npy',p)
            blends.append(dict(name=name,alpha=alpha,space=space,mean_mape=float(np.mean([s['MAPE'] for s in scores])),comparison=c,scores=scores))
    write(folder/'result.json',dict(rows=rows,best=best,blends=blends,source=sha(__file__),exposed_history=True,assumption='positive support y>=1; approximate fitted lognormal quantiles'))
    print('TAIL10',best['config'],best['mean_mape'],[(r['name'],r['mean_mape']) for r in blends],flush=True)

if __name__=='__main__':main()
