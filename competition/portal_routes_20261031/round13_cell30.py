"""Cell30 frequency stability and peak-risk follow-up. No hidden labels."""
from round11_cell30 import directions,load as old_load,ORIGINS,ALL
from common import *
from round05_fusion import metric_function
from scipy.optimize import minimize
import argparse

OUT=ROOT.parent/'round13_cell30_20261102'
OLD=ROOT.parent/'round11_cell30_20261102'

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def prepare():
    d=Data();(OUT/'prepared').mkdir(parents=True,exist_ok=True)
    rec={r['origin']:r for r in read(OLD/'learned/frequency_mean_0.001_1.0/result.json')['records']}
    records=[]
    for o in ALL:
        a=old_load(o);b=np.load(OLD/f'selected/prediction_{o}.npy');z,names=directions(a,'frequency');beta=np.array(rec[o].get('beta',[0.]*16))
        support=rec[o].get('support',0);z[support:]=0
        slow=z[...,::2]@beta[::2];fast=z[...,1::2]@beta[1::2]
        risk=.25*(np.load(OLD/f'shape/risk_toto_0.1/prediction_{o}.npy')-a['b'])
        smooth=.5*(np.load(OLD/f'shape/gaussian_1_0.5/prediction_{o}.npy')-a['b'])+.5*(np.load(OLD/f'shape/median_3_0.5/prediction_{o}.npy')-a['b'])
        np.testing.assert_allclose(a['b']+slow+fast+risk+smooth,b,rtol=1e-12,atol=1e-8)
        np.savez_compressed(OUT/'prepared'/f'{o}.npz',b=b,r06=a['b'],z=z,beta=beta,slow=slow,fast=fast,risk=risk,smooth=smooth,anchor=b-slow-fast)
        records.append(dict(origin=o,fast_budget_fraction=float(beta[1::2].sum()/max(beta.sum(),1e-12)),names=names,beta=beta.tolist(),
            round11_sha=sha(OLD/f'selected/prediction_{o}.npy'),source_features_sha=sha(OLD/'prepared'/f'{o}.npz')))
    write(OUT/'inputs.json',dict(data=d.fingerprint,records=records,source=sha(__file__),component_replay=True,exposed_history=True))

def assess(ps):
    d=Data();scores=[evaluate(d,o,ps[o]) for o in ORIGINS];refs=[evaluate(d,o,load(o)['b']) for o in ORIGINS];c=compare(scores,refs)
    raw=int(sum(np.mean([s[k] for s in scores])<np.mean([r[k] for r in refs]) for k in KEYS))
    leave=[dict(omitted=o,comparison=compare([s for j,s in enumerate(scores) if j!=i],[s for j,s in enumerate(refs) if j!=i])) for i,o in enumerate(ORIGINS)]
    stable=all(r['comparison']['gain_percent']>0 and r['comparison']['metric_wins']>=4 for r in leave)
    return dict(scores=scores,comparison=c,raw_metric_wins=raw,qualifies=qualifies(c,6) and raw>=4,
        stable=stable,all_five=qualifies(c,6) and raw==5 and c['metric_wins']==5,leave_one_origin_out=leave)

def save(name,ps,**meta):
    folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():
        assert p.shape==(289,30) and np.isfinite(p).all() and (p>=0).all();np.save(folder/f'prediction_{o}.npy',p)
    row=dict(name=name,**assess(ps),**meta);write(folder/'result.json',row);print(name,row['comparison'],row['stable'],flush=True);return row

def protection(d,o,a,kind):
    prefix=d.values[:o];b=a['b']
    if kind=='uniform':return np.ones_like(b)
    if kind=='high_flow':return 1-1/(1+(b/1e6)**2)
    if kind=='volatile':
        cv=prefix[-288:].std(0)/(prefix[-288:].mean(0)+1);return np.broadcast_to(cv/(1+cv),b.shape)
    raise ValueError(kind)

def diagnose():
    d=Data();aa={o:load(o) for o in ALL};rows=[];parts=[]
    for component in ['slow','fast','risk','smooth']:
        rows.append(save('ablation/remove_'+component,{o:a['b']-a[component] for o,a in aa.items()},component=component))
    for o,a in aa.items():
        b=a['b'];delta=b-a['r06'];entry=dict(origin=o,mean_relative_adjustment=float(np.mean(abs(delta)/(a['r06']+1))),
            high_predicted_adjustment=float(delta[b>=1e6].mean()),component_rms={k:float(np.sqrt(np.mean(a[k]**2))) for k in ['slow','fast','risk','smooth']})
        if o<1728:
            y=d.values[o:o+289];sse=(b-y)**2-(a['r06']-y)**2
            entry['segments']={label:dict(count=int(mask.sum()),sse_delta=float(sse[mask].sum()),mae_delta=float((abs(b-y)-abs(a['r06']-y))[mask].sum())) for label,mask in [('predicted_low',b<3e5),('predicted_middle',(b>=3e5)&(b<1e6)),('predicted_high',b>=1e6)]}
        parts.append(entry)
    write(OUT/'diagnosis.json',dict(ablations=rows,components=parts))

def screen():
    d=Data();aa={o:load(o) for o in ALL};rows=[]
    for kind in ['uniform','high_flow','volatile']:
        for fraction in [.25,.5,1.]:
            ps={o:a['b']-fraction*protection(d,o,a,kind)*a['fast'] for o,a in aa.items()}
            rows.append(save(f'protection/fast_{kind}_{fraction}',ps,kind=kind,fraction=fraction))
    for component in ['total','gate']:
        for fraction in [.25,.5,1.]:
            ps={}
            for o,a in aa.items():
                delta=a['b']-a['r06'] if component=='total' else a['fast']+a['slow']
                # Center only the already-generated correction, not future observations.
                level=np.broadcast_to(delta.mean(0),delta.shape);ps[o]=(a['b']-fraction*level).clip(0)
            rows.append(save(f'protection/center_{component}_{fraction}',ps,component=component,fraction=fraction))
    write(OUT/'protection/result.json',dict(rows=rows))

def mature(d,aa,o):
    ys=[];bb=[];anchors=[];zz=[];tt=[];gg=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);a=aa[s];ys.append(d.values[s:s+n]);bb.append(a['b'][:n]);anchors.append(a['anchor'][:n]);zz.append(a['z'][:n]);tt.extend(range(s,s+n));gg.extend([s]*n)
    if not tt:return None
    return dict(y=np.concatenate(ys),b=np.concatenate(bb),anchor=np.concatenate(anchors),z=np.concatenate(zz),times=np.array(tt),groups=np.array(gg))

def fit(pack,fast_penalty,peak_guard,omit=None):
    use=np.ones(len(pack['y']),dtype=bool) if omit is None else pack['groups']!=omit
    y,b,anchor,z,tt,gg=[pack[k][use] for k in ['y','b','anchor','z','times','groups']]
    _,ix,cnt=np.unique(tt,return_inverse=True,return_counts=True);w=1/cnt[ix];m=z.shape[-1]
    selections=[np.ones(len(y),bool)]+[gg==g for g in np.unique(gg)]
    fns=[]
    for s in selections:
        fn=metric_function(y[s],anchor[s],z[s],w[s]);scale=metric_function(y[s],b[s],(anchor[s]-b[s])[...,None],w[s])(np.ones(1))[0]
        fns.append((fn,scale))
    # Additional prediction-selected high-flow SSE constraint uses past labels only.
    mask=(b>=1e6);ww=np.broadcast_to(w[:,None],b.shape)*mask;den=ww.sum()
    base_sse=max(float((ww*(b-y)**2).sum()/max(den,1)),1e-12)
    def peak(beta):
        error=anchor+z@beta-y;v=(ww*error**2).sum()/max(den,1)/base_sse
        g=2*np.einsum('tc,tck->k',ww*error,z)/max(den,1)/base_sse;return v,g
    cache={}
    def calc(beta):
        key=tuple(beta)
        if cache.get('key')!=key:
            pairs=[fn(beta) for fn,scale in fns];v=np.concatenate([v*scale for (v,g),(fn,scale) in zip(pairs,fns)]);j=np.concatenate([g*scale[:,None] for (v,g),(fn,scale) in zip(pairs,fns)])
            cache.update(key=key,v=v,j=j)
        return cache['v'],cache['j']
    reg=np.ones(m)*.001;reg[1::2]+=fast_penalty
    def objective(beta):
        v,j=calc(beta);return v[:5].mean()+np.dot(reg,beta**2),j[:5].mean(0)+2*reg*beta
    cons=[dict(type='ineq',fun=lambda x:.5-x.sum(),jac=lambda x:-np.ones(m)),dict(type='ineq',fun=lambda x:1.002-calc(x)[0],jac=lambda x:-calc(x)[1])]
    if peak_guard and den>0:cons.append(dict(type='ineq',fun=lambda x:1-peak(x)[0],jac=lambda x:-peak(x)[1]))
    r=minimize(objective,np.zeros(m),jac=True,method='SLSQP',bounds=[(0,.5)]*m,constraints=cons,options=dict(maxiter=200,ftol=1e-10))
    accepted=bool(r.success and calc(r.x)[0].max()<=1.002001 and r.x.sum()<=.500001 and (not peak_guard or den==0 or peak(r.x)[0]<=1.000001))
    return r.x,dict(accepted=accepted,success=bool(r.success),message=str(r.message),fit_ratios=calc(r.x)[0].tolist(),peak_sse_ratio=float(peak(r.x)[0]),last_label=int(tt.max()),omitted=omit)

def refit():
    d=Data();aa={o:load(o) for o in ALL};rows=[]
    for fast_penalty in [.001,.02,.1]:
        for peak_guard in [False,True]:
            variants={False:{},True:{}};records=[]
            for o,a in aa.items():
                pack=mature(d,aa,o)
                if pack is None:
                    for ps in variants.values():ps[o]=a['b']
                    records.append(dict(origin=o,fit=False));continue
                beta,info=fit(pack,fast_penalty,peak_guard);base_beta=beta if info['accepted'] else a['beta'];members=[base_beta];jack=[]
                groups=np.unique(pack['groups'])
                if len(groups)>=3:
                    for group in groups:
                        v,vi=fit(pack,fast_penalty,peak_guard,int(group));members.append(v if vi['accepted'] else a['beta']);jack.append(vi)
                bag=np.mean(members,axis=0)
                for do_bag,ps in variants.items():ps[o]=a['anchor']+a['z']@(bag if do_bag else base_beta)
                records.append(dict(origin=o,beta=base_beta.tolist(),bag_beta=bag.tolist(),solver=info,jackknife=jack))
            for do_bag,ps in variants.items():
                for shrink in [.5,1.]:
                    cur={o:a['b']+shrink*(ps[o]-a['b']) for o,a in aa.items()}
                    rows.append(save(f'refit/p{fast_penalty}_peak{peak_guard}_bag{do_bag}_s{shrink}',cur,fast_penalty=fast_penalty,peak_guard=peak_guard,bag=do_bag,shrink=shrink,records=records))
    write(OUT/'refit/result.json',dict(rows=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','diagnose','screen','refit']);args=p.parse_args();globals()[args.command]()
