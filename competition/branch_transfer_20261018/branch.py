"""Finite pure-LSTM improvement transfer onto an existing foundation ensemble.

Pure models are frozen; no foundation output enters their training or selection.
"""
from pathlib import Path
import os,sys,json,time,argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'))
import common as c
PURE=PROJECT/'lstm_refine_20261018';PURE_ID='head09_alpha0p25'
OLD=PROJECT/'lstm_accuracy_next/runs/final/ensemble/equal_average'
MEMBER=PROJECT/'lstm_shapelevel_next/runs/final/candidate0/equal_average'
NEW=PURE/'runs/cache_final'/PURE_ID
G=PROJECT/'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'
STRUCTURES=['additive','relative'];EXCLUDES=[None,0,1,2,3,4];TOL=1e-8
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):c.write_json(p,x)
def pure_binding():
    registration=read(PURE/'runs/cache_registration.json');f=read(PURE/'runs/cache_frozen.json')
    assert registration==f['registered']==dict(source=c.sha(PURE/'cache_complement.py'),protocol=c.sha(PURE/'cache_protocol.json'),core=c.sha(PROJECT/'lstm_scratch/lstm_lab/core.py'))
    first=f['candidates'][0];assert first['id']==PURE_ID
    assert first['recipe']=={OLD.relative_to(PROJECT).as_posix():.75,MEMBER.relative_to(PROJECT).as_posix():.25}
    return first
def fixed_inputs(origins):
    return {p.relative_to(PROJECT).as_posix():c.sha(p) for o in origins for p in [OLD/f'{o}.npy',MEMBER/f'{o}.npy',NEW/f'{o}.npy',G/f'{o}.npy',c.BASE/f'{o}.npy']}
def source_files():
    return [ROOT/'branch.py',PROJECT/'innovation_20261018/common.py',PROJECT/'lstm_scratch/lstm_lab/core.py',PURE/'cache_complement.py',PURE/'cache_protocol.json',PURE/'runs/cache_registration.json',PURE/'runs/cache_frozen.json',PROJECT/'foundation_gate_20261018/runs/frozen.json']
def register():
    assert not (ROOT/'protocol.json').exists();pure=pure_binding()
    write(ROOT/'protocol.json',dict(created_unix=time.time(),data=c.Data().fingerprint,development=c.DEV,confirmation=c.CONF,final=1728,
        structures=STRUCTURES,excludes=EXCLUDES,transfer_fits=12,matched_calibration_controls=6,ratio_tolerance=TOL,
        objective_reference=c.BASE.relative_to(PROJECT).as_posix(),published_anchor=G.relative_to(PROJECT).as_posix(),
        pure_candidate=PURE_ID,pure_recipe=pure['recipe'],source_sha256={p.relative_to(PROJECT).as_posix():c.sha(p) for p in source_files()},
        development_input_sha256=fixed_inputs(c.DEV),
        prediction='g is published gate forecast. additive d=clip(new-old,-.5*g,.5*g); relative d=clip(g*(new-old)/(old+1),-.5*g,.5*g). p=g*(1+cal)+alpha*d. Only frozen prediction inputs; never future truth routing.',
        bounds='alpha[0,1];cal[-.005,.005];p>=.495*g>=0 by clipping.',
        objective='Mean15DEV ratios vs originaltarget + .001*alpha^2+.01*cal^2; control penalty .01*cal^2. SLSQP zero init, analytic gradients, maxiter300,ftol1e-11.',
        constraints='Each DEVfoldmetric vs originaltarget AND publishedg <=1.02. Protected metric subset averages vs publishedg<=1. Six subsets all5 or each possible4. Float ratio tolerance1e-8 uniformly applied in feasibility and selection.',
        selection='Both references require actual>=4mean improvements>1e-8ratio, positiveoverallmean,majorityfoldmeans better,and maxsingle<=1.02+1e-8. Prefer actual5means vs g. Freeze at most2:best5 then bestmean distinct. Ranking lowest originaltarget meanerror, then smaller coefficientnorm then name. Calibrationcontrols diagnostic only.',
        confirmation_procedure='Do not load CONF/final new pure forecasts until parent explicitly releases after pureagent generates ALL7. Freeze DEVfirst,write release record, then one fixed evaluation. No switching purecandidate or CONF refits.',
        disclosure='All windows repeatedly inspected across earlier research, overlapping and not a blind independent test. Pure candidate independently selected on pureDEV before this transfer; this study applies its change to a hybrid ensemble, does not train pureLSTM on external predictions.',
        no_GPU=True,no_new_training=True,no_GitHub_or_competition_submission=True))
    write(ROOT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__,CPU_threads=4))
    print('REGISTERED',c.sha(ROOT/'protocol.json'),flush=True)
def guard():
    p=read(ROOT/'protocol.json');assert p['data']==c.Data().fingerprint;pure_binding()
    for field in ['source_sha256','development_input_sha256']:
        for path,h in p[field].items():assert c.sha(PROJECT/path)==h,path
    return p
def array(folder,o):
    a=np.load(folder/f'{o}.npy',allow_pickle=False).astype(np.float64)
    assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all();return a
def direction(g,old,new,structure):
    change=new-old
    if structure=='relative':change=g*change/(old+1)
    elif structure!='additive':raise ValueError(structure)
    return np.clip(change,-.5*g,.5*g)
def design(o,structure,control=False):
    g=array(G,o)
    if control:return g,g[...,None]
    old=array(OLD,o);new=array(NEW,o);member=array(MEMBER,o)
    assert np.array_equal(new,.75*old+.25*member),'Pure cache changed or wrong candidate'
    return g,np.stack([direction(g,old,new,structure),g],axis=-1)
class Score:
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
            self.refs[name]=np.array([[c.metrics(data.values[o:o+289],array(path,o))[k] for k in c.METRICS] for o in self.origins]);self.refs[name][:,:2]/=1e6
        self.cache=None
    def calc(self,x):
        if self.cache is not None and np.array_equal(x,self.cache[0]):return self.cache[1:]
        error=self.b+np.einsum('fnk,k->fn',self.d,x)-self.y;sign=np.sign(error);rmse=np.sqrt(np.mean(error**2,1))
        v=np.einsum('fmn,fn->fm',self.w,abs(error));g=np.einsum('fmn,fn,fnk->fmk',self.w,sign,self.d)
        rg=np.einsum('fn,fnk->fk',error,self.d)/self.n/rmse[:,None]
        values=np.column_stack([v[:,0],rmse,v[:,1:]]);grads=np.concatenate([g[:,:1],rg[:,None],g[:,1:]],1)
        ratios={name:values/ref for name,ref in self.refs.items()};gradient={name:grads/ref[...,None] for name,ref in self.refs.items()}
        self.cache=x.copy(),ratios,gradient;return ratios,gradient
    def predictions(self,x):return {o:(self.b[i]+self.d[i]@x).reshape(289,217)*1e6 for i,o in enumerate(self.origins)}
def report(pred,origins,reference):
    data=c.Data();rows=[]
    for o in origins:
        y=data.values[o:o+289];m=c.metrics(y,pred[o]);ref=c.metrics(y,array(reference,o));r=np.array([m[k]/ref[k] for k in c.METRICS])
        rows.append(dict(origin=o,metrics=m,reference_metrics=ref,ratios=r.tolist(),mean_gain_percent=float(100*(1-r.mean()))))
    ratios=np.array([r['ratios'] for r in rows]);mean=ratios.mean(0);wins=int((mean<1-TOL).sum());folds=int((ratios.mean(1)<1-TOL).sum())
    eligible=bool(wins>=4 and folds>len(origins)/2 and ratios.mean()<1-TOL and ratios.max()<=1.02+TOL)
    return dict(folds=rows,mean_gain_percent=float(100*(1-ratios.mean())),metric_gain_percent=dict(zip(c.METRICS,(100*(1-mean)).tolist())),metric_wins=wins,fold_wins=folds,worst_single_deterioration_percent=float(max(0,100*(ratios.max()-1))),eligible=eligible,preferred=bool(eligible and wins==5),ratio_tolerance=TOL)
def regularizer(x):
    penalty=np.array([.01]) if len(x)==1 else np.array([.001,.01]);return np.sum(penalty*x*x),2*penalty*x
def fit(structure,excluded,control=False):
    score=Score(structure,control);k=score.k;protected=[i for i in range(5) if i!=excluded]
    def fun(x):
        v,g=score.calc(x);p,pg=regularizer(x);return v['target'].mean()+p,g['target'].mean((0,1))+pg
    def cons(x):
        v,g=score.calc(x)
        return np.r_[(1.02-v['target']).ravel(),(1.02-v['published']).ravel(),1-v['published'].mean(0)[protected]],np.vstack([-g['target'].reshape(-1,k),-g['published'].reshape(-1,k),-g['published'].mean(0)[protected]])
    result=minimize(lambda x:fun(x)[0],np.zeros(k),jac=lambda x:fun(x)[1],method='SLSQP',bounds=[(0,1)]*(k-1)+[(-.005,.005)],constraints=[dict(type='ineq',fun=lambda x:cons(x)[0],jac=lambda x:cons(x)[1])],options=dict(maxiter=300,ftol=1e-11))
    pred=score.predictions(result.x);target=report(pred,c.DEV,c.BASE);published=report(pred,c.DEV,G)
    for name,r in [('target',target),('published',published)]:assert np.allclose(score.calc(result.x)[0][name],[x['ratios'] for x in r['folds']],rtol=0,atol=1e-11)
    name=('calibration_control' if control else structure)+'_exclude_'+('none' if excluded is None else c.METRICS[excluded])
    folder=ROOT/'runs/development'/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in pred.items():np.save(folder/f'{o}.npy',p)
    valid=bool(result.success and cons(result.x)[0].min()>=-TOL)
    row=dict(name=name,structure=structure,excluded=excluded,control=control,coefficients=result.x.tolist(),optimizer_success=bool(result.success),optimizer_message=str(result.message),minimum_slack=float(cons(result.x)[0].min()),valid=valid,target=target,published=published,
        eligible_for_freeze=bool(not control and valid and target['eligible'] and published['eligible']),predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.DEV})
    write(folder/'result.json',row);return row
def verify():
    guard();checks=[]
    for structure in STRUCTURES:
        score=Score(structure);x=np.array([.021234,.0001234]);v,g=score.calc(x);p,pg=regularizer(x)
        for j in range(len(x)):
            step=np.eye(2)[j]*1e-7;plus=score.calc(x+step)[0];minus=score.calc(x-step)[0]
            for reference in ['target','published']:
                error=float(abs((plus[reference]-minus[reference])/2e-7-g[reference][...,j]).max());assert error<.001
                checks.append(dict(structure=structure,reference=reference,coefficient=j,gradient_max_error=error))
            penaltyfd=(regularizer(x+step)[0]-regularizer(x-step)[0])/2e-7;assert abs(penaltyfd-pg[j])<1e-9
        for o in c.DEV:
            anchor=array(G,o);old=array(OLD,o);new=array(NEW,o);d=direction(anchor,old,new,structure)
            assert np.array_equal(direction(anchor,old,old,structure),np.zeros_like(old))
            assert (d>=-.5*anchor).all() and (d<=.5*anchor).all()
            assert (anchor*.995+d>=0).all() and (anchor*1.005+d>=0).all()
        pred=score.predictions(x)
        for name,reference in [('target',c.BASE),('published',G)]:
            r=report(pred,c.DEV,reference);assert np.allclose(v[name],[r['ratios'] for r in r['folds']],rtol=0,atol=1e-11)
    write(ROOT/'runs/verification.json',dict(passed=True,gradients=checks,regularizer_gradient=True,new_equals_old_zero_direction=True,nonnegative_bound='.495*g',pure_recipe_exact=True,prediction_function_no_truth_parameter=True,canonical_metrics_consistent=True,CONF_read=False))
    print('VERIFY_PASS',flush=True)
def search():
    guard();assert (ROOT/'runs/verification.json').exists();assert not (ROOT/'runs/frozen.json').exists();rows=[];controls=[]
    for structure in STRUCTURES:
        for excluded in EXCLUDES:
            r=fit(structure,excluded);rows.append(r);write(ROOT/'runs/development.json',dict(candidates=rows,controls=controls));print('FIT',r['name'],r['target']['mean_gain_percent'],r['published']['mean_gain_percent'],r['published']['metric_wins'],r['eligible_for_freeze'],flush=True)
    for excluded in EXCLUDES:
        controls.append(fit('additive',excluded,True));write(ROOT/'runs/development.json',dict(candidates=rows,controls=controls))
def freeze():
    guard();assert not (ROOT/'runs/frozen.json').exists();dev=read(ROOT/'runs/development.json');assert len(dev['candidates'])==12 and len(dev['controls'])==6
    eligible=[r for r in dev['candidates'] if r['eligible_for_freeze']];key=lambda r:(-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name'])
    preferred=sorted([r for r in eligible if r['published']['preferred']],key=key);chosen=preferred[:1]
    for row in sorted(eligible,key=key):
        if not any(all(np.allclose(np.load(PROJECT/row['predictions'][str(o)]['path'],allow_pickle=False),np.load(PROJECT/r['predictions'][str(o)]['path'],allow_pickle=False),rtol=1e-10,atol=1e-6) for o in c.DEV) for r in chosen):chosen.append(row)
        if len(chosen)==2:break
    write(ROOT/'runs/frozen.json',dict(created_unix=time.time(),protocol_sha256=c.sha(ROOT/'protocol.json'),development_sha256=c.sha(ROOT/'runs/development.json'),verification_sha256=c.sha(ROOT/'runs/verification.json'),selected=chosen,CONF_not_read=True,pure_candidate=PURE_ID,post_confirmation_exploration=True))
    print('FROZEN',[(r['name'],r['target']['mean_gain_percent'],r['published']['mean_gain_percent'],r['published']['metric_wins']) for r in chosen],flush=True)
def frozen():
    guard();f=read(ROOT/'runs/frozen.json');assert f['protocol_sha256']==c.sha(ROOT/'protocol.json') and f['development_sha256']==c.sha(ROOT/'runs/development.json') and f['verification_sha256']==c.sha(ROOT/'runs/verification.json')
    for row in f['selected']:
        for entry in row['predictions'].values():assert c.sha(PROJECT/entry['path'])==entry['sha256']
    return f
def predict(row,o):
    g,d=design(o,row['structure'],row.get('control',False));p=g+d@np.array(row['coefficients']);assert np.isfinite(p).all() and (p>=0).all();return p
def confirm():
    f=frozen();release=read(ROOT/'confirmation_release.json');assert release['parent_authorized'] is True and release['frozen_sha256']==c.sha(ROOT/'runs/frozen.json')
    assert not (ROOT/'runs/confirmation.json').exists();write(ROOT/'runs/confirmation_binding.json',dict(frozen_sha256=c.sha(ROOT/'runs/frozen.json'),release_sha256=c.sha(ROOT/'confirmation_release.json'),input_sha256=fixed_inputs(c.ALL+[1728])))
    sys.path.insert(0,str(PROJECT/'foundation_gate_20261018'));from predict_frozen import write_official
    data=c.Data();rows=[]
    for recipe in f['selected']:
        pred={o:predict(recipe,o) for o in c.ALL+[1728]};folder=ROOT/'runs/final'/recipe['name'];folder.mkdir(parents=True,exist_ok=True)
        for o,p in pred.items():np.save(folder/f'{o}.npy',p)
        csv=folder/'candidate_official.csv';write_official(csv,pred[1728],data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist(),data.columns)
        reports={reference:{name:report(pred,origins,base) for name,origins in [('development',c.DEV),('confirmation',c.CONF),('all',c.ALL)]} for reference,base in [('target',c.BASE),('published',G)]}
        for reference in reports:assert abs(reports[reference]['development']['mean_gain_percent']-recipe[reference]['mean_gain_percent'])<1e-9
        rows.append(dict(name=recipe['name'],recipe=recipe,**reports,qualifies_upgrade=bool(reports['target']['all']['eligible'] and reports['published']['all']['eligible']),one_percent_met=bool(reports['target']['all']['eligible'] and reports['published']['all']['eligible'] and reports['target']['all']['mean_gain_percent']>=1),
            predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.ALL+[1728]},official_csv=dict(path=csv.relative_to(PROJECT).as_posix(),sha256=c.sha(csv),shape=[289,218])))
    write(ROOT/'runs/confirmation.json',dict(frozen_sha256=c.sha(ROOT/'runs/frozen.json'),candidates=rows,post_confirmation_exploration=True,independent_blind_validation=False,additional_tuning=False))
    print('CONFIRMATION',[(r['name'],r['target']['all']['mean_gain_percent'],r['published']['all']['mean_gain_percent'],r['published']['all']['metric_wins'],r['published']['all']['fold_wins'],r['qualifies_upgrade']) for r in rows],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','verify','search','freeze','confirm']);a=ap.parse_args();globals()[a.command]()
