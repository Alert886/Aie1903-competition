"""Fixed lag288 innovations: component substitution and independent expert combinations."""
from pathlib import Path
import sys,os,time,argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4');sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'branch_transfer_20261018'))
import branch as shared
import runtime
c=shared.c;read=shared.read;write=shared.write;report=shared.report;G=shared.G
SMALL=PROJECT/'foundation_toto_20261018/runs_v2/forecasts/raw_joint_c576'
EXPERTS=[v['name'] for v in runtime.configs()]+['seasonal_zero'];STRUCTURES=[f'{n}__{k}' for n in EXPERTS for k in ['component_replace','independent']];EXCLUDES=[None,0,1,2,3,4];TOL=1e-8
MEDIAN_WEIGHT=.5434514105979565;OLD_CAL=.003213100078256729
def guard():
    p,reg=runtime.guard(False)
    v=read(ROOT/'runs/model_verification_dev.json');assert v['passed'] and v['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
    return p,reg
def median(folder,o):
    path=folder/f'{o}.npy';m=read(path.with_suffix('.json'));assert m['sha256']==c.sha(path)
    assert m['protocol_sha256']==c.sha(PROJECT/'foundation_toto_20261018/protocol_v2.json') and m['prefix_mutation']
    raw=np.load(path,allow_pickle=False);assert raw.shape==(217,9,289)
    return raw[:,m['quantiles'].index(.5),:].T

def expert(name,o):
    path=ROOT/'runs/forecasts'/name/f'{o}.npy';m=read(path.with_suffix('.json'))
    assert m['sha256']==c.sha(path) and m['protocol_sha256']==c.sha(ROOT/'protocol.json')
    assert m['source_registration_sha256']==c.sha(ROOT/'source_registration.json') and m['prefix_mutation']
    a=np.load(path,allow_pickle=False);assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
    return a

def direction(pub,b,qsmall,qbig,structure):
    if structure.endswith('component_replace'):return MEDIAN_WEIGHT*b/(b+1e6)*(qbig-qsmall)
    if structure.endswith('independent'):return pub/(pub+1e6)*(qbig-pub)
    raise ValueError(structure)
def design(o,structure,control=False):
    pub=shared.array(G,o)
    if control:return pub,pub[...,None]
    b=c.current(o);d=direction(pub,b,median(SMALL,o),expert(structure.split('__')[0],o),structure)
    return pub,np.stack([d,pub],axis=-1)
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
    lam=np.array([.01]) if len(x)==1 else np.array([.001,.01]);return np.sum(lam*x*x),2*lam*x
def fit(structure,excluded,control=False):
    score=Score(structure,control);k=score.k;protected=[i for i in range(5) if i!=excluded]
    def fun(x):
        v,g=score.calc(x);p,pg=regularizer(x);return v['target'].mean()+p,g['target'].mean((0,1))+pg
    def cons(x):
        v,g=score.calc(x);vals=np.r_[(1.02-v['target']).ravel(),(1.02-v['published']).ravel(),.9999-v['published'].mean(0)[protected]]
        grads=np.vstack([-g['target'].reshape(-1,k),-g['published'].reshape(-1,k),-g['published'].mean(0)[protected]])
        if structure.endswith('component_replace') and not control:vals=np.r_[vals,1+x[1]-x[0]];grads=np.vstack([grads,[-1.,1.]])
        return vals,grads
    upper=1. if structure.endswith('component_replace') else .6
    result=minimize(lambda x:fun(x)[0],np.zeros(k),jac=lambda x:fun(x)[1],method='SLSQP',bounds=[(0,upper)]*(k-1)+[(-.005,.005)],constraints=[dict(type='ineq',fun=lambda x:cons(x)[0],jac=lambda x:cons(x)[1])],options=dict(maxiter=300,ftol=1e-11))
    pred=score.predictions(result.x);target=report(pred,c.DEV,c.BASE);published=report(pred,c.DEV,G)
    for name,r in [('target',target),('published',published)]:assert np.allclose(score.calc(result.x)[0][name],[x['ratios'] for x in r['folds']],rtol=0,atol=1e-11)
    name=('calibration_control' if control else structure)+'_exclude_'+('none' if excluded is None else c.METRICS[excluded]);folder=ROOT/'runs/development'/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in pred.items():np.save(folder/f'{o}.npy',p)
    valid=bool(result.success and cons(result.x)[0].min()>=-TOL)
    row=dict(name=name,structure=structure,excluded=excluded,control=control,coefficients=result.x.tolist(),optimizer_success=bool(result.success),optimizer_message=str(result.message),minimum_slack=float(cons(result.x)[0].min()),valid=valid,target=target,published=published,
        eligible_for_freeze=bool(not control and valid and target['eligible'] and published['eligible']),predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.DEV})
    write(folder/'result.json',row);return row
def verify():
    guard();checks=[];endpoints=[]
    for structure in STRUCTURES:
        score=Score(structure);x=np.array([.021234,.0001234]);v,g=score.calc(x);p,pg=regularizer(x)
        for j in range(2):
            step=np.eye(2)[j]*1e-7;plus=score.calc(x+step)[0];minus=score.calc(x-step)[0]
            for ref in ['target','published']:
                error=float(abs((plus[ref]-minus[ref])/2e-7-g[ref][...,j]).max());assert error<.001;checks.append(dict(structure=structure,reference=ref,coefficient=j,max_error=error))
            fd=(regularizer(x+step)[0]-regularizer(x-step)[0])/2e-7;assert abs(fd-pg[j])<1e-9
        pred=score.predictions(x)
        for ref,base in [('target',c.BASE),('published',G)]:assert np.allclose(v[ref],[r['ratios'] for r in report(pred,c.DEV,base)['folds']],rtol=0,atol=1e-11)
    for name in EXPERTS:
        for o in c.DEV:
            b=c.current(o);pub,d=design(o,name+'__component_replace');small=median(SMALL,o);new=expert(name,o)
            reconstructed=(1+OLD_CAL)*b+MEDIAN_WEIGHT*b/(b+1e6)*(small-b)
            swap=(1+OLD_CAL)*b+MEDIAN_WEIGHT*b/(b+1e6)*(new-b)
            assert np.allclose(pub,reconstructed,rtol=1e-12,atol=1e-7)
            assert np.array_equal(pub+d@np.zeros(2),pub)
            err=float(abs(pub+d@np.array([1.,0.])-swap).max())
            assert np.allclose(pub+d@np.array([1.,0.]),swap,rtol=1e-12,atol=1e-7)
            for alpha,cal in [(0.,-.005),(.995,-.005),(1.,0.),(1.,.005)]:assert (pub+d@np.array([alpha,cal])>=0).all() and alpha<=1+cal
            endpoints.append(dict(name=name,origin=o,alpha_zero_exact=True,alpha_one_swap_max_difference=err))
    write(ROOT/'runs/verification.json',dict(passed=True,gradients=checks,canonical_metrics_consistent=True,component_endpoints=endpoints,alpha_le_1_plus_cal_nonnegative=True,prediction_no_truth_parameter=True,CONF_read=False))
    print('VERIFY_PASS',flush=True)
def search():
    guard();assert (ROOT/'runs/verification.json').exists();assert not (ROOT/'runs/frozen.json').exists();rows=[];controls=[]
    for structure in STRUCTURES:
        for excluded in EXCLUDES:
            r=fit(structure,excluded);rows.append(r);write(ROOT/'runs/development.json',dict(candidates=rows,controls=controls));print('FIT',r['name'],r['target']['mean_gain_percent'],r['published']['mean_gain_percent'],r['published']['metric_wins'],r['eligible_for_freeze'],flush=True)
    for excluded in EXCLUDES:
        controls.append(fit('component_replace',excluded,True));write(ROOT/'runs/development.json',dict(candidates=rows,controls=controls))
def freeze():
    guard();assert not (ROOT/'runs/frozen.json').exists();dev=read(ROOT/'runs/development.json');assert len(dev['candidates'])==84 and len(dev['controls'])==6
    eligible=[r for r in dev['candidates'] if r['eligible_for_freeze']];key=lambda r:(-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name'])
    preferred=sorted([r for r in eligible if r['published']['preferred']],key=key);chosen=preferred[:1]
    for row in sorted(eligible,key=key):
        if not any(all(np.allclose(np.load(PROJECT/row['predictions'][str(o)]['path'],allow_pickle=False),np.load(PROJECT/r['predictions'][str(o)]['path'],allow_pickle=False),rtol=1e-10,atol=1e-6) for o in c.DEV) for r in chosen):chosen.append(row)
        if len(chosen)==2:break
    write(ROOT/'runs/frozen.json',dict(created_unix=time.time(),protocol_sha256=c.sha(ROOT/'protocol.json'),source_registration_sha256=c.sha(ROOT/'source_registration.json'),development_sha256=c.sha(ROOT/'runs/development.json'),verification_sha256=c.sha(ROOT/'runs/verification.json'),selected=chosen,CONF_not_read=True,post_confirmation_exploration=True))
    print('FROZEN',[(r['name'],r['target']['mean_gain_percent'],r['published']['mean_gain_percent'],r['published']['metric_wins']) for r in chosen],flush=True)
def frozen():
    guard();f=read(ROOT/'runs/frozen.json');assert f['protocol_sha256']==c.sha(ROOT/'protocol.json') and f['source_registration_sha256']==c.sha(ROOT/'source_registration.json') and f['development_sha256']==c.sha(ROOT/'runs/development.json') and f['verification_sha256']==c.sha(ROOT/'runs/verification.json')
    for r in f['selected']:
        for e in r['predictions'].values():assert c.sha(PROJECT/e['path'])==e['sha256']
    return f
def predict(row,o):
    pub,d=design(o,row['structure'],row.get('control',False));p=pub+d@np.array(row['coefficients']);assert np.isfinite(p).all() and (p>=0).all();return p
def confirm():
    f=frozen();assert f['selected'];assert not (ROOT/'runs/confirmation.json').exists()
    inputs={p.relative_to(PROJECT).as_posix():c.sha(p) for o in c.ALL+[1728] for p in [SMALL/f'{o}.npy',SMALL/f'{o}.json',c.BASE/f'{o}.npy',G/f'{o}.npy']}
    for row in f['selected']:
        for o in c.ALL+[1728]:
            path=ROOT/'runs/forecasts'/row['structure'].split('__')[0]/f'{o}.npy'
            for file in [path,path.with_suffix('.json')]:inputs[file.relative_to(PROJECT).as_posix()]=c.sha(file)
    write(ROOT/'runs/confirmation_binding.json',dict(frozen_sha256=c.sha(ROOT/'runs/frozen.json'),input_sha256=inputs))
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
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['verify','search','freeze','confirm']);a=ap.parse_args();globals()[a.command]()
