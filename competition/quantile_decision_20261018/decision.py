"""Finite native-quantile point decision experiment; no new model training."""
from pathlib import Path
import os,sys,json,time,argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4');sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'branch_transfer_20261018'))
import branch as shared
c=shared.c;read=shared.read;write=shared.write;report=shared.report
TOTO=PROJECT/'foundation_toto_20261018';G=shared.G;TOL=1e-8
STRUCTURES=['shared','partitioned'];EXCLUDES=[None,0,1,2,3,4];QUANTILES=[.3,.5,.7]
def initial():
    old=read(PROJECT/'foundation_gate_20261018/runs/frozen.json')['selected'][0]
    assert old['name']=='load1000000_all_exclude_M6';w,zero,cal=old['coefficients'];assert zero==0
    return np.array([0.,w,0.,cal])
def fixed_inputs(origins):
    result={}
    for o in origins:
        q=TOTO/'runs_v2/forecasts/raw_joint_c576'/f'{o}.npy'
        for p in [q,q.with_suffix('.json'),c.BASE/f'{o}.npy',G/f'{o}.npy']:result[p.relative_to(PROJECT).as_posix()]=c.sha(p)
    return result
def sources():return [ROOT/'decision.py',PROJECT/'branch_transfer_20261018/branch.py',PROJECT/'innovation_20261018/common.py',PROJECT/'lstm_scratch/lstm_lab/core.py',TOTO/'protocol_v2.json',TOTO/'run_v2.py',PROJECT/'foundation_gate_20261018/runs/frozen.json']
def register():
    assert not (ROOT/'protocol.json').exists()
    write(ROOT/'protocol.json',dict(created_unix=time.time(),data=c.Data().fingerprint,development=c.DEV,confirmation=c.CONF,final=1728,
        structures=STRUCTURES,quantiles=QUANTILES,excludes=EXCLUDES,decision_fits=12,matched_calibration_fits=6,ratio_tolerance=TOL,initial_coefficients=initial().tolist(),
        original_target=c.BASE.relative_to(PROJECT).as_posix(),published_reference=G.relative_to(PROJECT).as_posix(),
        source_sha256={p.relative_to(PROJECT).as_posix():c.sha(p) for p in sources()},development_input_sha256=fixed_inputs(c.DEV),
        motivation='Previously observed median-only tradeoffs and failed pure-increment transfer motivate different native quantile decision points. Best point forecasts depend on scoring loss. This finite empirical five-metric fit has no analytic Bayes-optimal guarantee; no new training or Bayesian reproduction.',
        prediction='b=originaltarget;g=b/(b+1e6). Shared d_tau=g*(q_tau-b), tau=.3/.5/.7. Partitioned d3=g*(1-g)*(q3-b),d5=g*(q5-b),d7=g*g*(q7-b). p=(1+cal)*b+sum(w_tau*d_tau). Features are frozen forecasts only.',
        bounds='w_tau>=0;sum(w)<=.6;cal[-.01,.01];p>=.39*b>=0.',
        objective='Mean15DEV metric ratios vs originaltarget + .01*((sumw)^2+w3^2+w7^2+cal^2). Matched cal-onlycontrol penalty .01*cal^2. Median-only exactly restores oldgate penalty. SLSQP maxiter300 ftol1e-11 analyticgradient. Initialize decisions at exact published median recipe; controls initialize same cal.',
        constraints='EachDEVfoldmetric originaltarget and publishedgate ratio<=1.02. Protected mean ratios vs publishedgate<=1. Sixsets:all5 or each4subset. Numericalratio tolerance1e-8 consistently applied.',
        selection='Require bothreferences >=4 actualmeanmetric wins>1e-8ratio,majorityDEVfoldmeanwins,positiveoverallgain,and2percentguard. Prefer5wins vs publishedgate. Freeze<=2 distinct:best5 thenbestmean ordered originaltargetmeanerror,coefficientnorm,name. Controls diagnostic only.',
        confirmation_procedure='AfterDEVfreeze onceCONF/final onlyselected candidates; emptyfreeze stops with failure. No postCONF changes to weights/quantilepoints/structure.',
        historical_disclosure='Explicitly new exploration after repeated priorCONF inspection, including conditionalwidth and priorfusion results. Overlapping historical windows are not an independent blind test.',
        literature=[dict(url='https://arxiv.org/abs/0912.0902',title='Making and Evaluating Point Forecasts',role='Primary decision-theoretic motivation only'),dict(url='https://www.sciencedirect.com/science/article/pii/S0169207010000063',title='Quantiles as optimal point forecasts',access='Publisher returned403; no unsupported claims drawn from unseen contents')],
        CPU_only=True,no_new_training=True,no_new_GPU=True,no_automatic_promotion=True))
    write(ROOT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__,CPU_threads=4))
    print('REGISTERED',c.sha(ROOT/'protocol.json'),flush=True)
def guard():
    p=read(ROOT/'protocol.json');assert p['data']==c.Data().fingerprint
    for field in ['source_sha256','development_input_sha256']:
        for path,h in p[field].items():assert c.sha(PROJECT/path)==h,path
    return p
def native(o):
    p=TOTO/'runs_v2/forecasts/raw_joint_c576'/f'{o}.npy';meta=read(p.with_suffix('.json'))
    assert c.sha(p)==meta['sha256'] and meta['protocol_sha256']==c.sha(TOTO/'protocol_v2.json') and meta['prefix_mutation']
    raw=np.load(p,allow_pickle=False);assert raw.shape==(217,9,289)
    qs=[raw[:,meta['quantiles'].index(q),:].T for q in QUANTILES]
    assert all(x.shape==(289,217) and np.isfinite(x).all() and (x>=0).all() for x in qs);return qs
def directions(b,qs,structure):
    g=b/(b+1e6);factors=[g,g,g] if structure=='shared' else [g*(1-g),g,g*g]
    assert structure in STRUCTURES
    return np.stack([f*(q-b) for f,q in zip(factors,qs)],axis=-1)
def design(o,structure,control=False):
    b=c.current(o)
    if control:return b,b[...,None]
    return b,np.concatenate([directions(b,native(o),structure),b[...,None]],axis=-1)
class Score(shared.Score):
    def __init__(self,structure,control=False):
        data=c.Data();self.origins=c.DEV;ds=[design(o,structure,control) for o in self.origins];self.k=ds[0][1].shape[-1]
        self.b=np.stack([b.ravel() for b,d in ds])/1e6;self.d=np.stack([d.reshape(-1,self.k) for b,d in ds])/1e6
        self.y=np.stack([data.values[o:o+289].ravel() for o in self.origins])/1e6;self.n=self.y.shape[1]
        self.w=np.zeros((len(self.origins),4,self.n));self.w[:,0]=1/self.n;self.w[:,1]=100/self.y/self.n
        for i in range(len(self.origins)):
            for j,t in enumerate([.3,1.]):
                mask=self.y[i]>=t;self.w[i,2+j,mask]=100/self.y[i,mask]/mask.sum()
        self.refs={}
        for name,path in [('target',c.BASE),('published',G)]:
            self.refs[name]=np.array([[c.metrics(data.values[o:o+289],shared.array(path,o))[k] for k in c.METRICS] for o in self.origins]);self.refs[name][:,:2]/=1e6
        self.cache=None
def regularizer(x):
    if len(x)==1:return .01*x[0]**2,.02*x
    w=x[:3];s=w.sum();cal=x[-1]
    return .01*(s*s+w[0]**2+w[2]**2+cal*cal),.02*np.array([s+w[0],s,s+w[2],cal])
def fit(structure,excluded,control=False):
    score=Score(structure,control);k=score.k;protected=[j for j in range(5) if j!=excluded]
    def fun(x):
        v,g=score.calc(x);p,pg=regularizer(x);return v['target'].mean()+p,g['target'].mean((0,1))+pg
    def cons(x):
        v,g=score.calc(x);values=np.r_[(1.02-v['target']).ravel(),(1.02-v['published']).ravel(),1-v['published'].mean(0)[protected]]
        gradients=np.vstack([-g['target'].reshape(-1,k),-g['published'].reshape(-1,k),-g['published'].mean(0)[protected]])
        if not control:values=np.r_[values,.6-x[:3].sum()];gradients=np.vstack([gradients,[-1.,-1.,-1.,0.]])
        return values,gradients
    x0=initial()[-1:] if control else initial()
    result=minimize(lambda x:fun(x)[0],x0,jac=lambda x:fun(x)[1],method='SLSQP',bounds=[(0,.6)]*(k-1)+[(-.01,.01)],constraints=[dict(type='ineq',fun=lambda x:cons(x)[0],jac=lambda x:cons(x)[1])],options=dict(maxiter=300,ftol=1e-11))
    pred=score.predictions(result.x);target=report(pred,c.DEV,c.BASE);published=report(pred,c.DEV,G)
    for name,r in [('target',target),('published',published)]:assert np.allclose(score.calc(result.x)[0][name],[x['ratios'] for x in r['folds']],rtol=0,atol=1e-11)
    name=('calibration_control' if control else structure)+'_exclude_'+('none' if excluded is None else c.METRICS[excluded]);folder=ROOT/'runs/development'/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in pred.items():np.save(folder/f'{o}.npy',p)
    valid=bool(result.success and cons(result.x)[0].min()>=-TOL)
    row=dict(name=name,structure=structure,excluded=excluded,control=control,coefficients=result.x.tolist(),optimizer_success=bool(result.success),optimizer_message=str(result.message),minimum_slack=float(cons(result.x)[0].min()),valid=valid,target=target,published=published,
        eligible_for_freeze=bool(not control and valid and target['eligible'] and published['eligible']),predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.DEV})
    write(folder/'result.json',row);return row
def verify():
    guard();checks=[];initial_checks=[]
    for structure in STRUCTURES:
        score=Score(structure);x=np.array([.007123,.431234,.004321,.001234]);v,g=score.calc(x);p,pg=regularizer(x)
        for j in range(4):
            step=np.eye(4)[j]*1e-7;plus=score.calc(x+step)[0];minus=score.calc(x-step)[0]
            for name in ['target','published']:
                error=float(abs((plus[name]-minus[name])/2e-7-g[name][...,j]).max());assert error<.001;checks.append(dict(structure=structure,reference=name,coefficient=j,max_error=error))
            penfd=(regularizer(x+step)[0]-regularizer(x-step)[0])/2e-7;assert abs(penfd-pg[j])<1e-9
        pred=score.predictions(x)
        for name,base in [('target',c.BASE),('published',G)]:assert np.allclose(v[name],[r['ratios'] for r in report(pred,c.DEV,base)['folds']],rtol=0,atol=1e-11)
        for o in c.DEV:
            b,d=design(o,structure);p=b+d@initial();expected=shared.array(G,o);err=float(abs(p-expected).max());assert np.allclose(p,expected,rtol=1e-12,atol=1e-7)
            assert (p>=.39*b).all();initial_checks.append(dict(structure=structure,origin=o,median_only_max_error=err))
    for w in [0.,.1,initial()[1],.6]:
        p=regularizer(np.array([0.,w,0.,.003]))[0];assert p==.01*(w*w+.003*.003)
    write(ROOT/'runs/verification.json',dict(passed=True,gradient_checks=checks,canonical_metrics_consistent=True,median_only_matches_published=initial_checks,median_only_penalty_exact=True,nonnegative_lower_bound='.39*b',prediction_no_truth_argument=True,CONF_read=False))
    print('VERIFY_PASS',flush=True)
def search():
    guard();assert (ROOT/'runs/verification.json').exists();assert not (ROOT/'runs/frozen.json').exists();rows=[];controls=[]
    for structure in STRUCTURES:
        for excluded in EXCLUDES:
            r=fit(structure,excluded);rows.append(r);write(ROOT/'runs/development.json',dict(candidates=rows,controls=controls));print('FIT',r['name'],r['target']['mean_gain_percent'],r['published']['mean_gain_percent'],r['published']['metric_wins'],r['eligible_for_freeze'],flush=True)
    for excluded in EXCLUDES:
        controls.append(fit('shared',excluded,True));write(ROOT/'runs/development.json',dict(candidates=rows,controls=controls))
def freeze():
    guard();assert not (ROOT/'runs/frozen.json').exists();dev=read(ROOT/'runs/development.json');assert len(dev['candidates'])==12 and len(dev['controls'])==6
    eligible=[r for r in dev['candidates'] if r['eligible_for_freeze']];key=lambda r:(-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name'])
    preferred=sorted([r for r in eligible if r['published']['preferred']],key=key);chosen=preferred[:1]
    for row in sorted(eligible,key=key):
        if not any(all(np.allclose(np.load(PROJECT/row['predictions'][str(o)]['path'],allow_pickle=False),np.load(PROJECT/r['predictions'][str(o)]['path'],allow_pickle=False),rtol=1e-10,atol=1e-6) for o in c.DEV) for r in chosen):chosen.append(row)
        if len(chosen)==2:break
    write(ROOT/'runs/frozen.json',dict(created_unix=time.time(),protocol_sha256=c.sha(ROOT/'protocol.json'),development_sha256=c.sha(ROOT/'runs/development.json'),verification_sha256=c.sha(ROOT/'runs/verification.json'),selected=chosen,CONF_not_read=True,post_confirmation_exploration=True))
    print('FROZEN',[(r['name'],r['target']['mean_gain_percent'],r['published']['mean_gain_percent'],r['published']['metric_wins']) for r in chosen],flush=True)
def frozen():
    guard();f=read(ROOT/'runs/frozen.json');assert f['protocol_sha256']==c.sha(ROOT/'protocol.json') and f['development_sha256']==c.sha(ROOT/'runs/development.json') and f['verification_sha256']==c.sha(ROOT/'runs/verification.json')
    for row in f['selected']:
        for e in row['predictions'].values():assert c.sha(PROJECT/e['path'])==e['sha256']
    return f
def predict(row,o):
    b,d=design(o,row['structure'],row.get('control',False));p=b+d@np.array(row['coefficients']);assert np.isfinite(p).all() and (p>=0).all();return p
def confirm():
    f=frozen();assert f['selected'],'No selected candidate; stop without readingCONF';assert not (ROOT/'runs/confirmation.json').exists()
    write(ROOT/'runs/confirmation_binding.json',dict(frozen_sha256=c.sha(ROOT/'runs/frozen.json'),input_sha256=fixed_inputs(c.ALL+[1728])))
    sys.path.insert(0,str(PROJECT/'foundation_gate_20261018'));from predict_frozen import write_official
    data=c.Data();rows=[]
    for recipe in f['selected']:
        pred={o:predict(recipe,o) for o in c.ALL+[1728]};folder=ROOT/'runs/final'/recipe['name'];folder.mkdir(parents=True,exist_ok=True)
        for o,p in pred.items():np.save(folder/f'{o}.npy',p)
        csv=folder/'candidate_official.csv';write_official(csv,pred[1728],data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist(),data.columns)
        reports={ref:{name:report(pred,origins,base) for name,origins in [('development',c.DEV),('confirmation',c.CONF),('all',c.ALL)]} for ref,base in [('target',c.BASE),('published',G)]}
        for ref in reports:assert abs(reports[ref]['development']['mean_gain_percent']-recipe[ref]['mean_gain_percent'])<1e-9
        rows.append(dict(name=recipe['name'],recipe=recipe,**reports,qualifies_upgrade=bool(reports['target']['all']['eligible'] and reports['published']['all']['eligible']),one_percent_met=bool(reports['target']['all']['eligible'] and reports['published']['all']['eligible'] and reports['target']['all']['mean_gain_percent']>=1),predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.ALL+[1728]},official_csv=dict(path=csv.relative_to(PROJECT).as_posix(),sha256=c.sha(csv),shape=[289,218])))
    write(ROOT/'runs/confirmation.json',dict(frozen_sha256=c.sha(ROOT/'runs/frozen.json'),candidates=rows,post_confirmation_exploration=True,independent_blind_validation=False,additional_tuning=False))
    print('CONFIRMATION',[(r['name'],r['target']['all']['mean_gain_percent'],r['published']['all']['mean_gain_percent'],r['published']['all']['metric_wins'],r['published']['all']['fold_wins'],r['qualifies_upgrade']) for r in rows],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','verify','search','freeze','confirm']);a=ap.parse_args();globals()[a.command]()
