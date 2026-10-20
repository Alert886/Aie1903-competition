"""Finite conditional shape control; selection is exploratory and uses DEV only."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
from scipy.optimize import minimize
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'distribution_shape_20261018'));import experiment as e
sys.path.insert(0,str(P/'branch_transfer_20261018'));import branch as b
G=P/'temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none'
MODES=['ecdf_absolute','ecdf_anchored']
GROUPS=['load_shape','global_shape','load_calibration']

def gates(g):
    # Ordered smooth transitions at the two published evaluation thresholds.
    s0=1/(1+(300000/np.maximum(g,1e-30))**4)
    s1=1/(1+(1000000/np.maximum(g,1e-30))**4)
    w=np.stack([1-s0,s0-s1,s1],-1)
    assert (w>=0).all() and np.allclose(w.sum(-1),1,atol=1e-15)
    return w

def design(a,o,g,group):
    w=gates(g) if group!='global_shape' else np.ones(g.shape+(1,))
    dd=[];names=[]
    if group!='load_calibration':
        for mode in MODES:
            d=e.shape_delta(a[o-288:o],g,mode)
            for k in range(w.shape[-1]):dd.append(d*w[...,k]);names.append(f'{mode}_band{k}')
    nshape=len(dd)
    for k in range(w.shape[-1]):dd.append(g*w[...,k]);names.append(f'cal_band{k}')
    return np.stack(dd,-1),names,nshape

def register():
    files=[Path(__file__),e.TRAIN,P/'distribution_shape_20261018/experiment.py',
        P/'branch_transfer_20261018/branch.py',P/'innovation_20261018/common.py',
        P/'lstm_scratch/lstm_lab/core.py',P/'calibration_continuation_20261018/development.json']
    files += [folder/f'{o}.npy' for folder in [G,e.B] for o in e.DEV]
    e.write(R/'protocol.json',dict(created_unix=time.time(),development=e.DEV,confirmation=e.CONF,
        sources={p.relative_to(P).as_posix():e.sha(p) for p in files},groups=GROUPS,
        observed_before_registration='Fixed second/third application helped only3/1 mean metrics onDEV. No conditional-shape fit orCONF read.',
        mechanism='Last288 prefix empirical absolute/median-anchored shape direction, each bounded±.5g; apply three ordered smooth forecast-load gates. s(t)=g^4/(g^4+t^4), weights(1-s(.3m),s(.3m)-s(1m),s(1m)). Uses currentforecast only; thresholds from official metric definition, not target labels.',
        controls='global_shape uses same2directions plusglobalcal; load_calibration has3gatedcalonly parameters. Controls eligible but clearlylabelled.',
        constraints='Shape coefficients>=0,total<=.3;cal perband[-.005,.005]. Dualrefs allfoldmetrics<=1.02. Protectedcurrentmeans<=1. Six subsets all5oreachoneexcluded. Balanced alsooverallcurrent<=1. Actualgate tol1e-8,>=4meanwins,overalllower,majorityfoldswins againstbothcurrent/fixedtarget.',
        fit_count=36,objectives=['fixedtarget_mean','maxprotected_current_plus_.05target_mean'],
        solver='SLSQP onezero start,z1;400iterations,ftol1e-11;penalty.01sumcoeff². Finite feasible unsuccessful results not convergenceproof.',
        selection='Prefer5currentmeanwins thenfixedtargetmean thennorm. Atmost2distinct,atmost1pergroup. Freeze beforeanyCONF; parentglobalrelease needed. Noextra thresholds/histories/retuning.',
        source_background='https://arxiv.org/abs/2108.03210 (functional-dependent calibration; does not validate this heuristic)',
        current=G.relative_to(P).as_posix(),target=e.B.relative_to(P).as_posix(),exploratory_historical=True))
    print('REGISTERED',e.sha(R/'protocol.json'))

def guard():
    for name,h in e.read(R/'protocol.json')['sources'].items():assert e.sha(P/name)==h,name

class Score(b.Score):
    def __init__(self,group):
        a=e.values();self.origins=e.DEV;gg=[e.load_ref(G,o) for o in e.DEV]
        dd=[design(a,o,g,group) for o,g in zip(e.DEV,gg)]
        self.k=len(dd[0][1]);self.nshape=dd[0][2];self.names=dd[0][1]
        self.b=np.stack([g.ravel() for g in gg])/1e6
        self.d=np.stack([d.reshape(-1,self.k) for d,_,_ in dd])/1e6
        self.y=np.stack([a[o:o+289].ravel() for o in e.DEV])/1e6;self.n=self.y.shape[1]
        self.w=np.zeros((3,4,self.n));self.w[:,0]=1/self.n;self.w[:,1]=100/self.y/self.n
        for i in range(3):
            for j,t in enumerate([.3,1]):
                mask=self.y[i]>=t;self.w[i,j+2,mask]=100/self.y[i,mask]/mask.sum()
        self.refs={}
        for key,folder in [('target',e.B),('current',G)]:
            self.refs[key]=np.stack([e.metrics(a[o:o+289],e.load_ref(folder,o)) for o in e.DEV]);self.refs[key][:,:2]/=1e6
        self.cache=None

def checks():
    guard();a=e.values();cases=[]
    for group in GROUPS:
        s=Score(group);x=np.r_[np.full(s.nshape,.012),np.full(s.k-s.nshape,.0001234)];v,j=s.calc(x)
        err=0
        for k in range(s.k):
            h=np.eye(s.k)[k]*1e-7;vp=s.calc(x+h)[0];vm=s.calc(x-h)[0]
            for ref in s.refs:err=max(err,float(abs((vp[ref]-vm[ref])/2e-7-j[ref][...,k]).max()))
        assert err<.001,err
        for o in e.DEV:
            g=e.load_ref(G,o);mut=a.copy();mut[o:]=1e15
            d,n,k=design(a,o,g,group)
            assert np.array_equal(d,design(mut,o,g,group)[0])
            assert np.array_equal(d,design(a[:o],o,g,group)[0])
            assert (g+np.einsum('ijk,k->ij',d,x)>=0).all()
        cases.append(dict(group=group,jacobian_max_abs=err,future_mutation_exact=True,prefix_truncation_exact=True))
    e.write(R/'cpu_checks.json',dict(passed=True,cases=cases,CONF_read=False))

def fit(group,excluded,balanced):
    s=Score(group);prot=[i for i in range(5) if i!=excluded]
    bounds=[(0,.3)]*s.nshape+[(-.005,.005)]*(s.k-s.nshape)+([(.8,1.02)] if balanced else [])
    initial=np.r_[np.zeros(s.k),1] if balanced else np.zeros(s.k)
    def obj(x):
        v,j=s.calc(x[:s.k]);c=x[:s.k];pen=.01*np.sum(c*c);grad=.02*c
        if balanced:return x[-1]+.05*v['target'].mean()+pen,np.r_[.05*j['target'].mean((0,1))+grad,1]
        return v['target'].mean()+pen,j['target'].mean((0,1))+grad
    def con(x):
        v,j=s.calc(x[:s.k]);margin=np.r_[.3-x[:s.nshape].sum(),(1.02-v['current']).ravel(),(1.02-v['target']).ravel(),1-v['current'].mean(0)[prot]]
        jac=np.vstack([np.r_[-np.ones(s.nshape),np.zeros(s.k-s.nshape)],-j['current'].reshape(-1,s.k),-j['target'].reshape(-1,s.k),-j['current'].mean(0)[prot]])
        if balanced:
            margin=np.r_[margin,1-v['current'].mean(),x[-1]-v['current'].mean(0)[prot]]
            jac=np.vstack([np.c_[jac,np.zeros(len(jac))],np.r_[-j['current'].mean((0,1)),0],np.c_[-j['current'].mean(0)[prot],np.ones(len(prot))]])
        return margin,jac
    opt=minimize(obj,initial,jac=True,method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=lambda x:con(x)[0],jac=lambda x:con(x)[1])],options=dict(maxiter=400,ftol=1e-11))
    c=opt.x[:s.k];pred=s.predictions(c);a=e.values();rr={key:e.score([a[o:o+289] for o in e.DEV],[pred[o] for o in e.DEV],[e.load_ref(folder,o) for o in e.DEV]) for key,folder in [('current',G),('target',e.B)]}
    for key in rr:np.testing.assert_allclose(s.calc(c)[0][key],rr[key]['ratios'],atol=1e-11,rtol=0)
    feasible=bool(np.isfinite(opt.x).all() and con(opt.x)[0].min()>=-e.TOL and all(lo-e.TOL<=z<=hi+e.TOL for z,(lo,hi) in zip(opt.x,bounds)))
    name=f'{group}_{"balanced" if balanced else "mean"}_exclude_'+('none' if excluded is None else e.KEYS[excluded]);files={}
    for o,prediction in pred.items():
        path=R/'runs/development'/name/f'{o}.npy';assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);np.save(path,prediction);files[str(o)]=dict(path=path.relative_to(P).as_posix(),sha256=e.sha(path))
    row=dict(name=name,group=group,excluded=excluded,balanced=balanced,coefficients=c.tolist(),directions=s.names,nshape=s.nshape,solver_success=bool(opt.success),solver_message=str(opt.message),iterations=int(opt.nit),min_constraint=float(con(opt.x)[0].min()),feasible=feasible,eligible=bool(feasible and all(v['eligible'] for v in rr.values())),**rr,predictions=files)
    e.write(R/'runs/development'/name/'result.json',row);return row

def develop():
    guard();assert e.read(R/'cpu_checks.json')['passed'];rows=[]
    for group in GROUPS:
        for balanced in [False,True]:
            for ex in [None,0,1,2,3,4]:
                row=fit(group,ex,balanced);rows.append(row);print(row['name'],row['current']['mean_gain_percent'],row['current']['metric_wins'],row['eligible'],flush=True)
    e.write(R/'development.json',dict(rows=rows,protocol_sha256=e.sha(R/'protocol.json'),CONF_read=False))
    rank=sorted([r for r in rows if r['eligible']],key=lambda r:(r['current']['metric_wins']!=5,-r['target']['mean_gain_percent'],sum(x*x for x in r['coefficients'])))
    selected=[]
    for r in rank:
        if any(q['group']==r['group'] for q in selected):continue
        if any(all(np.allclose(np.load(P/r['predictions'][str(o)]['path']),np.load(P/q['predictions'][str(o)]['path']),atol=1e-6,rtol=1e-10) for o in e.DEV) for q in selected):continue
        selected.append(r)
        if len(selected)==2:break
    e.write(R/'frozen.json',dict(selected=selected,protocol_sha256=e.sha(R/'protocol.json'),development_sha256=e.sha(R/'development.json'),CONF_read=False))
    print('FROZEN',[r['name'] for r in selected])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','checks','develop']);args=p.parse_args();globals()[args.mode]()
