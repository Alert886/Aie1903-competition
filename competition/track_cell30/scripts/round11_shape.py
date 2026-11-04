"""Follow-up: small shape corrections and balanced distribution decisions."""
from round11_cell30 import *
from scipy.ndimage import gaussian_filter1d,median_filter
from round05_expected_risk import expected_risk
from distribution_decision_round import prefix_scales

def shape_delta(a,kind,scale):
    b=a['b']
    if kind=='gaussian':target=gaussian_filter1d(b,scale,axis=0,mode='nearest')
    elif kind=='median':target=median_filter(b,size=(scale,1),mode='nearest')
    elif kind=='shift':
        ids=np.clip(np.arange(289)+scale,0,288);target=b[ids]
    elif kind=='amplitude':target=np.broadcast_to(b.mean(0),b.shape)
    else:raise ValueError(kind)
    return np.clip(target-b,-.1*b,.1*b)

def main():
    d=Data();aa={o:load(o) for o in ALL};rows=[]
    configs=[('gaussian',x) for x in [1,3,6]]+[('median',x) for x in [3,7,13]]+[('shift',x) for x in [-2,-1,1,2]]+[('amplitude',0)]
    for kind,scale in configs:
        for amount in [.1,.25,.5]:
            ps={o:a['b']+amount*shape_delta(a,kind,scale) for o,a in aa.items()}
            rows.append(save(f'shape/{kind}_{scale}_{amount}',ps,kind=kind,scale=scale,amount=amount))
    # Native density re-decision uses equal normalized five-risk weights.
    records=[];experts={};manifest=read(OUT/'inputs.json')
    for o in ALL:
        prior=[s for s in ORIGINS if s<o];ys=[];bs=[];tt=[]
        for s in prior:
            n=min(289,o-s);ys.append(d.values[s:s+n]);bs.append(aa[s]['b'][:n]);tt.extend(range(s,s+n))
        if tt:
            y=np.concatenate(ys);b=np.concatenate(bs);tt=np.array(tt);_,ix=np.unique(tt[::-1],return_index=True);ix=np.sort(len(tt)-1-ix);y=y[ix];b=b[ix]
            scales=metrics(y,b);freq=[float((y>0).mean()),float((y>=3e5).mean()),float((y>=1e6).mean())];last=int(tt.max())
        else:scales,freq=prefix_scales(d.values[:o]);last=o-1
        for k in ['toto','timesfm_log','timesfm_sqrt','chronos_log']:
            source=next(r for r in manifest['records'] if r['origin']==o)['sources'][k+'_quantiles']
            q=np.load(ROOT.parent/source['path']);assert sha(ROOT.parent/source['path'])==source['sha256']
            p,info=expected_risk(q,scales,freq);experts[k,o]=p;records.append(dict(origin=o,expert=k,last_label=last,scales=scales,frequencies=freq,**info))
        q=np.sort(np.concatenate([np.load(ROOT.parent/next(r for r in manifest['records'] if r['origin']==o)['sources'][k+'_quantiles']['path']) for k in ['toto','timesfm_log','timesfm_sqrt','chronos_log']]),axis=0)
        experts['pool',o],info=expected_risk(q,scales,freq)
    for k in ['toto','timesfm_log','timesfm_sqrt','chronos_log','pool']:
        for amount in [.1,.25,.5]:
            ps={o:a['b']+amount*np.clip(experts[k,o]-a['b'],-.25*a['b'],.25*a['b']) for o,a in aa.items()}
            rows.append(save(f'shape/risk_{k}_{amount}',ps,expert=k,amount=amount))
    write(OUT/'shape/result.json',dict(rows=rows,records=records))

if __name__=='__main__':main()
