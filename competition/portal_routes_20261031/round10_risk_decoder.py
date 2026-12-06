"""Separate Toto's positive lower tail from native central/peak risk decisions.

MAPE uses a truncated lognormal inverse-flow moment. MAE/RMSE and masked
MAPEs retain the empirical native quantiles, avoiding an extrapolated huge
lognormal mean. This is explicitly a hybrid risk approximation.
"""
from round10_toto_tail import *
from distribution_decision_round import prefix_scales

def scales_at(d,o,aa):
    bs=[];ms=[];ys=[];times=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);ys.append(d.values[s:s+n]);bs.append(aa[s]['b'][:n]);ms.append(aa[s]['m'][:n].clip(1));times.extend(range(s,s+n))
    if not ys:scales,_=prefix_scales(d.values[:o]);last=None
    else:
        # Use one latest available forecast for each duplicate target time.
        tt=np.array(times);_,reverse=np.unique(tt[::-1],return_index=True);idx=np.sort(len(tt)-1-reverse)
        y=np.concatenate(ys)[idx];b=np.concatenate(bs)[idx];m=np.concatenate(ms)[idx]
        scales=metrics(y,b);scales['MAPE']=metrics(y,m)['MAPE'];last=int(tt.max());assert last<o
    raw=d.values[:o];freq=[float((raw>0).mean()),float((raw>=1e4).mean()),float((raw>=1e5).mean())]
    return scales,freq,last

def decode(q,scales,freq,multiplier):
    mu,sd=parameters(q,'positive_fit');sigma=(1.5*sd).clip(.025,8);mu=mu+.5;shift=mu-sigma*sigma
    log_moment=-mu+.5*sigma*sigma+log_ndtr(shift/sigma)-log_ndtr(mu/sigma)
    inverse=np.exp(log_moment.clip(-30,0));levels=np.arange(1,10)[:,None,None]/10;zero=np.max(np.where(q<=0,levels,0),axis=0)
    weight=np.full_like(q,1/max(scales['MAE'],1e-6))
    for key,threshold,f in [(KEYS[3],1e4,freq[1]),(KEYS[4],1e5,freq[2])]:
        weight+=100*(q>=threshold)/(np.maximum(q,1)*max(f,1e-6)*max(scales[key],1e-6))
    low=np.zeros_like(mu);high=np.maximum(q[-1],1);mean=q.mean(0)
    for _ in range(40):
        p=(low+high)/2
        cdf=-np.expm1((log_ndtr((shift-np.log(p.clip(1)))/sigma)-log_ndtr(shift/sigma)).clip(-745,0))
        tail=100*(1-zero)*inverse*(2*cdf-1)/(max(freq[0],1e-6)*max(scales['MAPE'],1e-6))
        gradient=(weight*np.sign(p[None]-q)).mean(0)+(p-mean)/max(scales['RMSE']**2,1)+multiplier*tail
        low=np.where(gradient<0,p,low);high=np.where(gradient>=0,p,high)
    return (low+high)/2

def main():
    d=Data();aa={o:load(o) for o in ALL};refs=[evaluate(d,o,np.load(ROOT.parent/'round09_20261102/selected'/f'prediction_{o}.npy')) for o in ORIGINS]
    base={o:np.load(ROOT.parent/'round09_20261102/selected'/f'prediction_{o}.npy') for o in ALL}
    folder=OUT/'risk_decoder';folder.mkdir(exist_ok=True);rows=[]
    for mult in [.25,1,4]:
        experts={};records=[]
        for o in ALL:
            scales,freq,last=scales_at(d,o,aa);experts[o]=decode(aa[o]['q'],scales,freq,mult)
            records.append(dict(origin=o,last_fit_label=last,scales=scales,frequencies=freq))
        sub=folder/f'mult{mult}';sub.mkdir(exist_ok=True)
        for o,p in experts.items():np.save(sub/f'expert_{o}.npy',p)
        write(sub/'normalization.json',records)
        for weight,clip in itertools.product([.1,.25,.5],[.25,1.]):
            ps={o:np.maximum(base[o]+weight*np.clip(experts[o]-base[o],-clip*base[o],clip*base[o]),0) for o in ALL}
            scores=[evaluate(d,o,ps[o]) for o in ORIGINS];c=compare(scores,refs)
            name=f'm{mult}_w{weight}_c{clip}';target=folder/name;target.mkdir(exist_ok=True)
            for o,p in ps.items():np.save(target/f'prediction_{o}.npy',p)
            rows.append(dict(name=name,multiplier=mult,weight=weight,clip=clip,comparison=c,qualifies=qualifies(c,6),all_five=c['metric_wins']==5 and qualifies(c,6),scores=scores))
    ranked=sorted(rows,key=lambda r:(r['all_five'],r['qualifies'],r['comparison']['gain_percent']),reverse=True)
    write(folder/'result.json',dict(rows=rows,best=ranked[0],source=sha(__file__),exposed_history=True))
    print('RISK_DECODER10',ranked[0]['name'],ranked[0]['comparison'],flush=True)

if __name__=='__main__':main()
