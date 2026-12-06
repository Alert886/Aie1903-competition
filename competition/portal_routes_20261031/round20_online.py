"""Chronological policy selection: only observed past blocks may select this forecast."""
from round20_robust import *

def select(d,o,aa,pool):
    # Latest available origin per already observed timestamp; no duplicated labels.
    locations={}
    for s in ORIGINS:
        if s>=o:continue
        for h in range(min(289,o-s)):locations[s+h]=(s,h)
    times=np.array(sorted(locations));names=list(pool)
    if len(times)<288:return None,dict(reason='less_than_one_observed_day',last_label=int(times.max()) if len(times) else None)
    y=d.values[times];b=np.stack([aa[locations[t][0]]['b'][locations[t][1]] for t in times]);groups=(times-times.min())//72
    masks=[groups==k for k in np.unique(groups) if (groups==k).sum()>=36]
    if len(masks)<4:return None,dict(reason='fewer_than_four_observed_blocks',last_label=int(times.max()))
    refs=[metrics(y[mask],b[mask]) for mask in masks];gains=[]
    for name in names:
        p=np.stack([pool[name][locations[t][0]][locations[t][1]] for t in times])
        scores=[metrics(y[mask],p[mask]) for mask in masks]
        gains.append([[1-score[k]/max(ref[k],1e-12) for k in KEYS] for score,ref in zip(scores,refs)])
    gains=np.array(gains);rng=np.random.default_rng(42);ids=rng.integers(0,len(masks),(128,len(masks)))
    bootstrap=gains[:,ids,:].mean(2);mean=gains.mean(1)
    confidence=(((bootstrap>0).sum(-1)>=4)&(bootstrap.mean(-1)>0)).mean(-1)
    eligible=(confidence>=.8)&((mean>0).sum(-1)>=4)&(mean.mean(-1)>0)&(mean.min(-1)>=-.002)
    lower=np.quantile(bootstrap.mean(-1),.1,axis=1)
    chosen=int(np.argmax(np.where(eligible,lower,-np.inf))) if eligible.any() else None
    return names[chosen] if chosen is not None else None,dict(last_label=int(times.max()),block_count=len(masks),names=names,
         mean_gains=mean.tolist(),four_metric_confidence=confidence.tolist(),eligible=eligible.tolist(),lower_mean_gain=lower.tolist(),selected=names[chosen] if chosen is not None else 'round16')

def run():
    d=Data();aa={o:load(o) for o in ALL};screen=read(OUT/'screen.json');assert screen['complete']
    pool={r['name']:{o:np.load(OUT/'runs'/r['name']/f'prediction_{o}.npy') for o in ALL} for r in screen['rows']}
    # A frozen deterministic shape policy is available before new calibrators mature.
    pool['prior_round18']={o:np.load(ROOT.parent/f'round18_grid273_20261103/predictions/prediction_{o}.npy') for o in ALL}
    ps={};records=[]
    for o in ALL:
        chosen,info=select(d,o,aa,pool);ps[o]=pool[chosen][o] if chosen else aa[o]['b'].copy();records.append(dict(origin=o,**info))
    folder=OUT/'runs/online_selector';folder.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
    row=dict(name='online_selector',records=records,source=sha(__file__),**assess(ps,aa));write(folder/'result.json',row)
    print('ONLINE20',row['comparison'],row['qualifies'],[(r['origin'],r.get('selected','round16')) for r in records],flush=True)

if __name__=='__main__':run()
