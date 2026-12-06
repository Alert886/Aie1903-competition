"""Pre-registered temporal/distribution complementarity; all selection uses DEV only."""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
from scipy.optimize import minimize
R=Path(__file__).resolve().parent;P=R.parent
sys.path.insert(0,str(P/'foundation_temporal_20261018'));import temporal as t
sys.path.insert(0,str(P/'distribution_shape_20261018'));import experiment as e
sys.path.insert(0,str(P/'branch_transfer_20261018'));import branch as b
COARSE=[c['name'] for c in t.configs() if c['block']>1]
SHAPE=[c['name'] for c in e.CONFIGS]
GROUPS={'temporal':COARSE,'distribution':SHAPE,'joint':COARSE+SHAPE,
        'raw_context_controls':['raw_fullprefix_control','raw5_control']}

def write(p,v):e.write(p,v)
def sha(p):return e.sha(p)
def read(p):return e.read(p)

def register():
    sources=[Path(__file__),P/'foundation_temporal_20261018/temporal.py',
        P/'foundation_temporal_20261018/protocol.json',P/'foundation_temporal_20261018/source_registration.json',
        P/'distribution_shape_20261018/experiment.py',P/'distribution_shape_20261018/protocol.json',
        P/'distribution_shape_20261018/check_v2.py',P/'distribution_shape_20261018/check_protocol_v2.json',
        P/'distribution_shape_20261018/frozen.json',P/'branch_transfer_20261018/branch.py',
        P/'innovation_20261018/common.py',P/'lstm_scratch/lstm_lab/core.py']
    write(R/'joint_protocol.json',dict(created_unix=time.time(),groups=GROUPS,development=e.DEV,confirmation=e.CONF,
        source_sha256={p.relative_to(P).as_posix():sha(p) for p in sources},
        rationale='Single distribution corrections improved only3 metrics; register complementary groups BEFORE reading any newToto forecasts or scores. Nonnegative bounded aggregation can offset different error directions. This is an adaptive exploratory extension, not a preplanned blind trial.',
        observed_before_registration='Completed sixdistribution mapping experts/42fits,zeroeligible; no newToto predictions/scores read by root at registration.',
        fits=54,objectives=['mean_target','max_protected_published_plus_.05mean_target'],
        equation='p=g*(1+cal)+sum(alpha_j*d_j),alpha>=0,sum(alpha)<=.3,cal in[-.005,.005]; all d bounded±.5g; penalty .01sum(alpha²)+.01cal²',
        constraints='Everyfoldmetric vs stableandfixedtarget<=1.02;protected stablemetricmeans<=1;balanced objective additionally allstablemean<=1 and epigraph z>=eachprotectedmean. Six subsets all5oreachoneexcluded. No artificial .9999 margin; strict actual gate tolerance1e-8.',
        solver='SLSQP zeroalpha/cal,z1,maxiter400,ftol1e-11,analyticgradients. Fixed2objectives*4groups*6subsets48fits +6mean calonly controls. Feasible finite unsuccessful proposal may pass actual eligibility but is not convergence proof.',
        selection='Both stable and target: >=4 strictmeanwins,meanlower,majorityfoldwins,worst<=2%+1e-6percentagepoints. Prefer5wins then fixedtargetmean then coefficientnorm. Freeze atmost2 distinct predictioncandidates. Controls can be selected onlyif their actual contribution nonzero, labelledcontext/control.',
        CONF_policy='NoCONFuntilallbranchfreezes recorded in global_frozen.json. Frozen candidates only, no refitting onCONF. Allwindows previouslyexposed/overlapping.',
        no_new_GPU=True,no_official_submission=True))
    print('JOINT_REGISTERED',sha(R/'joint_protocol.json'))

def guard():
    for name,h in read(R/'joint_protocol.json')['source_sha256'].items():assert sha(P/name)==h,name
    t.guard();e.verify()

def design(origin,names):
    a=e.values();g=e.load_ref(e.G,origin);directions=[]
    for name in names:
        if name in SHAPE:
            cfg=next(c for c in e.CONFIGS if c['name']==name);d=e.delta_for(a,origin,g,cfg)
        else:
            q,k=t.expert(name,origin);d=t.direction(g,q,k)
        assert np.isfinite(d).all() and (np.abs(d)<=.5*g+1e-8).all()
        directions.append(d)
    return g,np.stack(directions+[g],-1)

class Score(b.Score):
    def __init__(self,names):
        self.origins=e.DEV;self.k=len(names)+1;ds=[design(o,names) for o in self.origins]
        a=e.values();self.b=np.stack([v.ravel() for v,d in ds])/1e6
        self.d=np.stack([d.reshape(-1,self.k) for v,d in ds])/1e6
        self.y=np.stack([a[o:o+289].ravel() for o in self.origins])/1e6;self.n=self.y.shape[1]
        self.w=np.zeros((3,4,self.n));self.w[:,0]=1/self.n;self.w[:,1]=100/self.y/self.n
        for i in range(3):
            for j,threshold in enumerate([.3,1]):
                mask=self.y[i]>=threshold;self.w[i,j+2,mask]=100/self.y[i,mask]/mask.sum()
        self.refs={}
        for name,folder in [('target',e.B),('published',e.G)]:
            self.refs[name]=np.stack([e.metrics(a[o:o+289],e.load_ref(folder,o)) for o in self.origins])
            self.refs[name][:,:2]/=1e6
        self.cache=None

def fit_one(group,names,excluded,balanced):
    s=Score(names);protected=[k for k in range(5) if k!=excluded]
    initial=np.r_[np.zeros(s.k),1.] if balanced else np.zeros(s.k)
    bounds=[(0,.3)]*(s.k-1)+[(-.005,.005)]+([(.8,1.02)] if balanced else [])
    def parts(x):return s.calc(x[:s.k])
    def objective(x):
        v,j=parts(x);c=x[:s.k];pen=.01*np.sum(c*c);pg=.02*c
        if balanced:return x[-1]+.05*v['target'].mean()+pen,np.r_[.05*j['target'].mean((0,1))+pg,1.]
        return v['target'].mean()+pen,j['target'].mean((0,1))+pg
    def constraints(x):
        v,j=parts(x);margin=np.r_[.3-x[:s.k-1].sum(),(1.02-v['published']).ravel(),
            (1.02-v['target']).ravel(),1-v['published'].mean(0)[protected]]
        jac=np.vstack([np.r_[-np.ones(s.k-1),0],-j['published'].reshape(-1,s.k),
            -j['target'].reshape(-1,s.k),-j['published'].mean(0)[protected]])
        if balanced:
            margin=np.r_[margin,1-v['published'].mean(),x[-1]-v['published'].mean(0)[protected]]
            jac=np.vstack([np.c_[jac,np.zeros(len(jac))],np.r_[-j['published'].mean((0,1)),0],
                np.c_[-j['published'].mean(0)[protected],np.ones(len(protected))]])
        return margin,jac
    opt=minimize(objective,initial,jac=True,method='SLSQP',bounds=bounds,
        constraints=[dict(type='ineq',fun=lambda x:constraints(x)[0],jac=lambda x:constraints(x)[1])],
        options=dict(maxiter=400,ftol=1e-11))
    x=opt.x;c=x[:s.k];assert np.isfinite(x).all()
    pred=s.predictions(c);reports={name:b.report(pred,e.DEV,folder) for name,folder in [('target',e.B),('published',e.G)]}
    feasible=bool(constraints(x)[0].min()>=-e.TOL and all(lo-e.TOL<=v<=hi+e.TOL for v,(lo,hi) in zip(x,bounds)))
    for name in reports:
        np.testing.assert_allclose(s.calc(c)[0][name],[r['ratios'] for r in reports[name]['folds']],atol=1e-11,rtol=0)
    name=f'{group}_{"balanced" if balanced else "mean"}_exclude_'+('none' if excluded is None else e.KEYS[excluded])
    folder=R/'runs/joint_development'/name;folder.mkdir(parents=True,exist_ok=True);paths={}
    for o,p in pred.items():
        path=folder/f'{o}.npy';assert not path.exists();np.save(path,p)
        paths[str(o)]=dict(path=path.relative_to(P).as_posix(),sha256=sha(path))
    row=dict(name=name,group=group,directions=names,excluded=excluded,balanced=balanced,coefficients=c.tolist(),
        epigraph=float(x[-1]) if balanced else None,solver_success=bool(opt.success),solver_message=str(opt.message),
        min_constraint=float(constraints(x)[0].min()),feasible=feasible,
        eligible=bool(feasible and names and all(v['eligible'] for v in reports.values())),**reports,predictions=paths)
    write(folder/'result.json',row);return row

def develop():
    guard();assert not (R/'joint_development.json').exists()
    # Bind all native inputs before any combination fit and verify no missing/newCONF inputs.
    paths=[]
    for o in e.DEV:
        paths.extend([e.G/f'{o}.npy',e.B/f'{o}.npy'])
        for cfg in t.configs():paths.extend([t.ROOT/'runs/forecasts'/cfg['name']/f'{o}.npy',t.ROOT/'runs/forecasts'/cfg['name']/f'{o}.json'])
        paths.append(t.SMALL/f'{o}.npy')
    write(R/'joint_input_binding.json',dict(protocol_sha256=sha(R/'joint_protocol.json'),
        files={p.relative_to(P).as_posix():sha(p) for p in paths}))
    checks=[]
    for group,names in GROUPS.items():
        s=Score(names);x=np.r_[np.full(s.k-1,.01/(s.k-1)),.0001234]
        v,j=s.calc(x)
        for k in range(s.k):
            step=np.eye(s.k)[k]*1e-7;plus=s.calc(x+step)[0];minus=s.calc(x-step)[0]
            for ref in ['target','published']:
                error=float(abs((plus[ref]-minus[ref])/2e-7-j[ref][...,k]).max())
                assert error<.001,error
                checks.append(dict(group=group,parameter=k,reference=ref,error=error))
    write(R/'joint_checks.json',dict(gradients=checks,passed=True,CONF_read=False))
    rows=[]
    for group,names in GROUPS.items():
        for balanced in [False,True]:
            for excluded in [None]+list(range(5)):
                row=fit_one(group,names,excluded,balanced);rows.append(row)
                print(row['name'],row['published']['mean_gain_percent'],row['published']['metric_wins'],row['eligible'],flush=True)
    for excluded in [None]+list(range(5)):rows.append(fit_one('calonly',[],excluded,False))
    write(R/'joint_development.json',dict(rows=rows,protocol_sha256=sha(R/'joint_protocol.json'),CONF_read=False))
    eligible=sorted([r for r in rows if r['eligible']],key=lambda r:(r['published']['metric_wins']!=5,
        -r['target']['mean_gain_percent'],sum(v*v for v in r['coefficients']),r['name']))
    chosen=[]
    for row in eligible:
        duplicate=any(all(np.allclose(np.load(P/row['predictions'][str(o)]['path']),
            np.load(P/q['predictions'][str(o)]['path']),rtol=1e-10,atol=1e-6) for o in e.DEV) for q in chosen)
        if not duplicate:chosen.append(row)
        if len(chosen)==2:break
    write(R/'joint_frozen.json',dict(selected=chosen,protocol_sha256=sha(R/'joint_protocol.json'),
        development_sha256=sha(R/'joint_development.json'),input_binding_sha256=sha(R/'joint_input_binding.json'),CONF_read=False))
    print('JOINT_FROZEN',[r['name'] for r in chosen])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','develop']);args=p.parse_args();globals()[args.mode]()
