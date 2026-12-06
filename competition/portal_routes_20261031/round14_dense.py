"""Dense rolling-origin Cell30 calibration and explicit full-fusion transfer."""
import os
os.environ['TRACK']='cell30'
from common import *
from round05_fusion import metric_function
from scipy.optimize import minimize
import argparse

OUT=ROOT.parent/'round14_dense_cell30_20261102'
ALL=sorted(set(range(360,1729,72))|{1439})
EVAL=[o for o in ALL if 576<=o<=1439]
OLD=[576,720,864,1008,1152,1439]
EXTRA=[o for o in EVAL if o not in OLD]
MODELS=['timesfm_raw','timesfm_log1p','chronos_log1p']

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def prepare():
    d=Data();(OUT/'prepared').mkdir(parents=True,exist_ok=True);records=[]
    for o in ALL:
        views=[];sources=[]
        for model in MODELS:
            p=RUN/f'round05_20261101/hybrid/{model}/quantiles_{o}.npy'
            if not p.exists():p=RUN/f'round06_20261101/calibration/native/{model}/quantiles_{o}.npy'
            q=np.load(p);assert q.shape==(9,289,30);views.append(q[4]);sources.append(dict(model=model,path=p.relative_to(ROOT.parent).as_posix(),sha256=sha(p)))
        pool=np.stack(views,-1);b=pool.mean(-1);a=dict(p=pool,b=b)
        if o in OLD+[1728]:a['full']=np.load(ROOT.parent/f'round11_cell30_20261102/selected/prediction_{o}.npy')
        assert np.isfinite(pool).all() and (pool>=0).all();np.savez_compressed(OUT/'prepared'/f'{o}.npz',**a)
        records.append(dict(origin=o,sources=sources))
    write(OUT/'inputs.json',dict(records=records,origins=ALL,evaluation=EVAL,extra=EXTRA,data=d.fingerprint,source=sha(__file__),exposed_history=True))

def basis(d,o,a,mode):
    b=a['b'];clock=np.broadcast_to(d.clock[o:o+289,None,:],(*b.shape,2));lead=np.broadcast_to((np.arange(289)/288-.5)[:,None],b.shape)
    experts=[np.clip(a['p'][...,i]-b,-.3*b,.3*b) for i in [0,1]]
    if mode=='shared':parts=[.1*b,.1*b*lead,*[.1*b*clock[...,j] for j in range(2)],*experts]
    else:
        low=1/(1+(b/3e5)**2);high=1-1/(1+(b/1e6)**2);groups=[low,1-low-high,high]
        parts=[.1*b*g for g in groups]+[v*g for v in experts for g in groups]+[.1*b*clock[...,j] for j in range(2)]+[.1*b*lead]
    return np.stack(parts,-1)

def mature(d,aa,zz,o):
    ys=[];bs=[];zs=[];tt=[];gg=[]
    for s in ALL:
        if s>=o:continue
        n=min(289,o-s);times=np.arange(s,s+n);take=times>=o-1152
        if not take.any():continue
        ys.append(d.values[s:s+n][take]);bs.append(aa[s]['b'][:n][take]);zs.append(zz[s][:n][take]);tt.extend(times[take]);gg.extend([s]*int(take.sum()))
    if not tt:return None
    return dict(y=np.concatenate(ys),b=np.concatenate(bs),z=np.concatenate(zs),times=np.array(tt),groups=np.array(gg))

def fit(pack,penalty):
    y,b,z,tt,gg=[pack[k] for k in ['y','b','z','times','groups']];_,ix,cnt=np.unique(tt,return_inverse=True,return_counts=True);w=1/cnt[ix];m=z.shape[-1]
    # Guard broad time blocks; tiny partially revealed origins are not independent groups.
    blocks=tt//288;selections=[np.ones(len(y),bool)]+[blocks==k for k in np.unique(blocks) if len(np.unique(tt[blocks==k]))>=72]
    funcs=[metric_function(y[s],b[s],z[s],w[s]) for s in selections];cache={}
    def calc(beta):
        key=tuple(beta)
        if cache.get('key')!=key:
            pairs=[f(beta) for f in funcs];cache.update(key=key,v=np.concatenate([v for v,j in pairs]),j=np.concatenate([j for v,j in pairs]))
        return cache['v'],cache['j']
    def objective(beta):
        v,j=calc(beta);return v[:5].mean()+penalty*np.dot(beta,beta),j[:5].mean(0)+2*penalty*beta
    cons=[dict(type='ineq',fun=lambda x:.5-np.abs(x).sum(),jac=lambda x:-np.sign(x)),dict(type='ineq',fun=lambda x:1.005-calc(x)[0],jac=lambda x:-calc(x)[1])]
    r=minimize(objective,np.zeros(m),jac=True,method='SLSQP',bounds=[(-.25,.25)]*m,constraints=cons,options=dict(maxiter=200,ftol=1e-10))
    accepted=bool(r.success and np.abs(r.x).sum()<=.500001 and calc(r.x)[0].max()<=1.005001 and objective(r.x)[0]<1)
    beta=r.x if accepted else np.zeros(m)
    return beta,dict(beta=beta.tolist(),accepted=accepted,success=bool(r.success),message=str(r.message),last_label=int(tt.max()),fit_ratios=calc(r.x)[0].tolist())

def compare_predictions(ps,origins,full=False):
    d=Data();scores=[evaluate(d,o,ps[o]) for o in origins];refs=[evaluate(d,o,load(o)['full' if full else 'b']) for o in origins]
    c=compare(scores,refs);raw=int(sum(np.mean([s[k] for s in scores])<np.mean([r[k] for r in refs]) for k in KEYS))
    return dict(comparison=c,raw_metric_wins=raw,qualifies=qualifies(c,len(origins)) and raw>=4,scores=scores,reference_scores=refs)

def run():
    d=Data();aa={o:load(o) for o in ALL};rows=[]
    for mode in ['shared','load']:
        zz={o:basis(d,o,a,mode) for o,a in aa.items()}
        for penalty in [.001,.01,.1]:
            ps={};records=[];folder=OUT/f'runs/{mode}_p{penalty}';folder.mkdir(parents=True,exist_ok=True)
            for o,a in aa.items():
                pack=mature(d,aa,zz,o)
                if pack is None:ps[o]=a['b'];records.append(dict(origin=o,fit=False));continue
                beta,info=fit(pack,penalty);delta=zz[o]@beta
                support=max(min(289,o-s) for s in ALL if s<o);delta[support:]=0;ps[o]=a['b']+delta
                assert info['last_label']<o and np.isfinite(ps[o]).all() and (ps[o]>=0).all();records.append(dict(origin=o,support=support,**info))
            for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
            dense=compare_predictions(ps,EVAL);extra=compare_predictions(ps,EXTRA);old=compare_predictions(ps,OLD)
            row=dict(name=f'{mode}_p{penalty}',mode=mode,penalty=penalty,records=records,dense=dense,extra=extra,old=old,
                qualifies=dense['qualifies'] and extra['qualifies'],source=sha(__file__))
            write(folder/'result.json',row);rows.append(row);print('DENSE14',row['name'],dense['comparison'],extra['comparison'],flush=True)
    write(OUT/'screen.json',dict(rows=rows))

def transfer():
    d=Data();rows=[];eligible=[r for r in read(OUT/'screen.json')['rows'] if r['qualifies']]
    for parent in eligible:
        for amount in [.1,.25,.5]:
            ps={}
            for o in OLD+[1728]:
                a=load(o);delta=np.load(OUT/'runs'/parent['name']/f'prediction_{o}.npy')-a['b']
                ps[o]=a['full']+amount*np.clip(delta,-.05*a['full'],.05*a['full'])
            checked=compare_predictions(ps,OLD,True);ss=checked['scores'];rr=checked['reference_scores']
            leave=[compare([s for j,s in enumerate(ss) if j!=i],[s for j,s in enumerate(rr) if j!=i]) for i in range(len(OLD))]
            stable=all(c['gain_percent']>0 and c['metric_wins']>=4 for c in leave)
            name=f"{parent['name']}_a{amount}";folder=OUT/'transfer'/name;folder.mkdir(parents=True,exist_ok=True)
            for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
            row=dict(name=name,parent=parent['name'],amount=amount,**checked,stable=stable,leave_one_origin_out=leave);write(folder/'result.json',row);rows.append(row)
            print('TRANSFER14',name,row['comparison'],stable,flush=True)
    write(OUT/'transfer.json',dict(rows=rows,eligible_parents=[r['name'] for r in eligible]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','transfer']);args=p.parse_args();globals()[args.command]()
