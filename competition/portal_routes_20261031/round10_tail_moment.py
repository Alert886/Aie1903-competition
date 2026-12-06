"""Blend Toto shape with causal inverse-flow tail moments; no hidden labels."""
from round10_toto_tail import *

def main():
    d=Data();aa={o:load(o) for o in ALL};ref=[evaluate(d,o,aa[o]['m']) for o in ORIGINS];rows=[];preds={}
    for length,rho,temp in itertools.product([288,1728],[.25,.5,.75],[1.,1.5]):
        ps={}
        for o in ALL:
            raw=d.values[max(0,o-length):o];pos=raw>0;n=pos.sum(0).clip(1)
            mean=(raw*pos).sum(0)/n;inv=np.where(pos,1/np.maximum(raw,1),0).sum(0)/n
            variance=np.log(np.maximum(mean*inv,1)).clip(.0025,25)
            mu,sigma=parameters(aa[o]['q'],'positive_fit')
            shape=np.sqrt((1-rho)*(temp*sigma)**2+rho*variance[None])
            ps[o]=decide(mu,shape,1,.25)
        scores=[evaluate(d,o,ps[o]) for o in ORIGINS];name=f'window{length}_rho{rho}_temp{temp}';preds[name]=ps
        rows.append(dict(name=name,length=length,rho=rho,temp=temp,mean_mape=float(np.mean([r['MAPE'] for r in scores])),comparison=compare(scores,ref),scores=scores))
    best=min(rows,key=lambda r:r['mean_mape']);folder=OUT/'tail_moment';folder.mkdir(exist_ok=True)
    for o,p in preds[best['name']].items():np.save(folder/f'best_{o}.npy',p)
    blends=[]
    for w in [.1,.25,.5]:
        scores=[];target=folder/f'log{w}';target.mkdir(exist_ok=True)
        for o in ALL:
            p=np.exp((1-w)*np.log(aa[o]['m'].clip(1))+w*np.log(preds[best['name']][o]));np.save(target/f'prediction_{o}.npy',p)
            if o<1728:scores.append(evaluate(d,o,p))
        blends.append(dict(weight=w,mean_mape=float(np.mean([r['MAPE'] for r in scores])),comparison=compare(scores,ref),scores=scores))
    write(folder/'result.json',dict(rows=rows,best=best,blends=blends,source=sha(__file__),exposed_history=True))
    print('MOMENT10',best['name'],best['mean_mape'],[(r['weight'],r['mean_mape']) for r in blends],flush=True)

if __name__=='__main__':main()
