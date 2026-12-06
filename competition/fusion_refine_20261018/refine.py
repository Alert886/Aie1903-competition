"""Finite distribution-width conditional gate refinement; historical exploration."""
from pathlib import Path
import argparse,os,sys,json,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'))
import common as c
TOTO=PROJECT/'foundation_toto_20261018'
PUBLISHED=PROJECT/'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'
STRUCTURES=['uniform','precision','signal'];EXCLUDES=[None,0,1,2,3,4]
TOL=1e-8;LAMBDA=.01
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):c.write_json(p,x)
def fixed_inputs(origins):
    out={}
    for o in origins:
        q=TOTO/'runs_v2/forecasts/raw_joint_c576'/f'{o}.npy'
        for p in [q,q.with_suffix('.json'),c.BASE/f'{o}.npy',PUBLISHED/f'{o}.npy']:
            if not p.exists():raise FileNotFoundError('Required frozen input absent: '+str(p))
            out[p.relative_to(PROJECT).as_posix()]=c.sha(p)
    return out
def sources():
    return [ROOT/'refine.py',PROJECT/'innovation_20261018/common.py',PROJECT/'lstm_scratch/lstm_lab/core.py',
        TOTO/'protocol_v2.json',TOTO/'run_v2.py',PROJECT/'foundation_gate_20261018/runs/frozen.json']
def register():
    assert not (ROOT/'protocol.json').exists()
    write(ROOT/'protocol.json',dict(created_unix=time.time(),data=c.Data().fingerprint,
        target_baseline=c.BASE.relative_to(PROJECT).as_posix(),published_reference=PUBLISHED.relative_to(PROJECT).as_posix(),
        development=c.DEV,confirmation=c.CONF,final=1728,ratio_tolerance=TOL,structures=STRUCTURES,excludes=EXCLUDES,
        gate_fits=18,matched_calibration_fits=6,lambda_value=LAMBDA,
        source_sha256={p.relative_to(PROJECT).as_posix():c.sha(p) for p in sources()},development_input_sha256=fixed_inputs(c.DEV),
        mechanism='Only fixed Toto raw_joint_c576 native q.1/.5/.9. Width=max(q.9-q.1,0). Precision r=(2*q.5+1)/(2*q.5+width+1); signal r=abs(q.5-b)/(abs(q.5-b)+.5*width+1). These are uncertainty proxies, not claimed calibrated probabilities.',
        prediction='Fixed load gate=b/(b+1e6); delta=(q.5-b)*loadgate. Uniform p=b*(1+cal)+w*delta. Conditional p=b*(1+cal)+[w1*r+w2*(1-r)]*delta. r uses forecast outputs only, never futuretruth. There is no new load threshold search.',
        bounds='Each expert coefficient independently[0,.6]; no sum constraint for conditional weights because r and1-r form convexpartition; cal[-.01,.01]. This ensures pointwiseeffectiveweight<=.6 and nonnegativepredictions.',
        regularizer='uniform:.01*(w*w+cal*cal); conditional:.01*[((w1+w2)/2)^2+(w1-w2)^2+cal^2]; control:.01*cal^2. Equalconditionalweights exactly recover uniformpenalty and predictions.',
        objective='Mean of15DEVfoldmetric ratios vs targetbaseline plus fixedregularizer. SLSQP, analyticgradient, maxiter300,ftol1e-11,zero initialization.',
        constraints='All15DEVfoldmetric ratios<=1.02. Sixfixedprotectedsets:all5meanratios<=1 or each of5possible4metric subsets<=1. Tolerance1e-8ratio used consistently for numericalfeasibility/retention, not a substantive2percent relaxation.',
        selection='Actual>=4mean improvements>1e-8ratio vs targetbaseline; overallgain>1e-6percent; majorityDEVfolds improve>1e-8ratio; maxsingle<=1.02+1e-8. Must also improve publishedgate DEV composite vs targetbaseline by>1e-8ratio AND have positive meanrelativegain vs published>1e-6percent. Freezeatmost2:best actual5 first,thenbestmean distinct eligibleprediction. Tie lower coefficientnorm then name. Matchedcalcontrols diagnostic only.',
        confirmation_procedure='AfterDEVfreeze,once evaluateonlyfrozen candidates onCONF and final1728; report targetbaseline and publishedreference. NoCONF-based refits or newstructures. An upgrade must pass originalreference sixfoldretention and improve publishedreference meanerror.',
        historical_disclosure='PriorCONF windows have been repeatedly inspected, including gate selection and previous failed joint blend. This is explicitly post-confirmation exploratory research, not a fresh holdout or blind validation.',
        exclusions='No univariateToto,newmodel,newtraining,loadthresholdsweep,CONF tuning,GitHub changes,orGPU.',
        history_review=['fusion_margin_next staticload/horizon gates','fusion_regime_next past-state/multimodel disagreement gates','foundation_gate_20261018 load-only Toto gate'],
        new_input_basis='Toto native predictive interval width; no prior per-cell CONF routing, no truefutureload mask in features. True labels appear only inDEVfitting/metrics or laterconfirmation metrics.'))
    write(ROOT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__,CPU_threads=4))
    print('REGISTERED',c.sha(ROOT/'protocol.json'),flush=True)
def guard():
    p=read(ROOT/'protocol.json');assert p['data']==c.Data().fingerprint
    for field in ['source_sha256','development_input_sha256']:
        for name,h in p[field].items():assert c.sha(PROJECT/name)==h,name
    return p
def quantiles(o):
    path=TOTO/'runs_v2/forecasts/raw_joint_c576'/f'{o}.npy';m=read(path.with_suffix('.json'))
    assert c.sha(path)==m['sha256'] and m['protocol_sha256']==c.sha(TOTO/'protocol_v2.json')
    assert m['prefix_mutation']
    raw=np.load(path,allow_pickle=False);assert raw.shape==(217,9,289)
    result=[raw[:,m['quantiles'].index(q),:].T for q in [.1,.5,.9]]
    assert all(np.isfinite(x).all() and (x>=0).all() for x in result)
    return result
def features(b,q,structure):
    low,median,high=q;delta=(median-b)*(b/(b+1e6))
    if structure=='uniform':return delta[...,None],dict(interval_crossings=int((high<low).sum()))
    width=np.maximum(high-low,0.)
    if structure=='precision':r=(2*median+1)/(2*median+width+1)
    elif structure=='signal':r=abs(median-b)/(abs(median-b)+.5*width+1)
    else:raise ValueError(structure)
    assert np.isfinite(r).all() and (r>=0).all() and (r<=1).all()
    return np.stack([delta*r,delta*(1-r)],axis=-1),dict(interval_crossings=int((high<low).sum()),r_min=float(r.min()),r_max=float(r.max()),r_mean=float(r.mean()))
def design(o,structure,control=False):
    b=c.current(o)
    if control:return b,b[...,None],{}
    d,info=features(b,quantiles(o),structure)
    return b,np.concatenate([d,b[...,None]],axis=-1),info
def regularizer(x,structure,control=False):
    if control:return LAMBDA*x[0]**2,np.array([2*LAMBDA*x[0]])
    if structure=='uniform':return LAMBDA*np.sum(x*x),2*LAMBDA*x
    a,b,cal=x;m=(a+b)/2;difference=a-b
    return LAMBDA*(m*m+difference*difference+cal*cal),LAMBDA*np.array([m+2*difference,m-2*difference,2*cal])
class Score:
    def __init__(self,structure,control=False):
        data=c.Data();self.origins=c.DEV
        designs=[design(o,structure,control) for o in self.origins]
        self.b=np.stack([b.ravel() for b,d,_ in designs])/1e6
        self.k=designs[0][1].shape[-1];self.d=np.stack([d.reshape(-1,self.k) for b,d,_ in designs])/1e6
        self.y=np.stack([data.values[o:o+289].ravel() for o in self.origins])/1e6;self.n=self.y.shape[1];F=len(self.origins)
        self.w=np.zeros((F,4,self.n));self.w[:,0]=1/self.n;self.w[:,1]=100/self.y/self.n
        for i in range(F):
            for j,t in enumerate([.3,1.]):
                mask=self.y[i]>=t;self.w[i,2+j,mask]=100/self.y[i,mask]/mask.sum()
        self.ref=np.array([[c.metrics(data.values[o:o+289],c.current(o))[k] for k in c.METRICS] for o in self.origins]);self.ref[:,:2]/=1e6
        self.cache=None
    def calc(self,x):
        if self.cache is not None and np.array_equal(x,self.cache[0]):return self.cache[1:]
        error=self.b+np.einsum('fnk,k->fn',self.d,x)-self.y;sign=np.sign(error)
        rmse=np.sqrt(np.mean(error**2,1));v=np.einsum('fmn,fn->fm',self.w,abs(error))
        g=np.einsum('fmn,fn,fnk->fmk',self.w,sign,self.d)
        rg=np.einsum('fn,fnk->fk',error,self.d)/self.n/rmse[:,None]
        ratios=np.column_stack([v[:,0],rmse,v[:,1:]])/self.ref
        gradients=np.concatenate([g[:,:1],rg[:,None],g[:,1:]],1)/self.ref[...,None]
        self.cache=x.copy(),ratios,gradients;return ratios,gradients
    def predictions(self,x):return {o:(self.b[i]+self.d[i]@x).reshape(289,217)*1e6 for i,o in enumerate(self.origins)}
def report(predictions,origins,reference=c.BASE):
    data=c.Data();rows=[]
    for o in origins:
        y=data.values[o:o+289];p=predictions[o];b=np.load(reference/f'{o}.npy',allow_pickle=False)
        m=c.metrics(y,p);ref=c.metrics(y,b);r=np.array([m[k]/ref[k] for k in c.METRICS])
        rows.append(dict(origin=o,metrics=m,reference_metrics=ref,ratios=r.tolist(),mean_gain_percent=float(100*(1-r.mean()))))
    ratios=np.array([r['ratios'] for r in rows]);average=ratios.mean(0)
    out=dict(folds=rows,mean_gain_percent=float(100*(1-ratios.mean())),metric_gain_percent=dict(zip(c.METRICS,(100*(1-average)).tolist())),
        metric_wins=int((average<1-TOL).sum()),fold_wins=int((ratios.mean(1)<1-TOL).sum()),
        worst_single_deterioration_percent=float(max(0,100*(ratios.max()-1))),ratio_tolerance=TOL)
    out['eligible']=bool(out['metric_wins']>=4 and out['fold_wins']>len(origins)/2 and ratios.mean()<1-TOL and ratios.max()<=1.02+TOL)
    out['preferred']=bool(out['eligible'] and out['metric_wins']==5)
    return out
def fit(structure,excluded,control=False):
    score=Score(structure,control);k=score.k;protected=[i for i in range(5) if i!=excluded]
    def fun(x):
        v,g=score.calc(x);p,pg=regularizer(x,structure,control);return v.mean()+p,g.mean((0,1))+pg
    def constraints(x):
        v,g=score.calc(x);return np.r_[(1.02-v).ravel(),1-v.mean(0)[protected]],np.vstack([-g.reshape(-1,k),-g.mean(0)[protected]])
    result=minimize(lambda x:fun(x)[0],np.zeros(k),jac=lambda x:fun(x)[1],method='SLSQP',
        bounds=[(0,.6)]*(k-1)+[(-.01,.01)],constraints=[dict(type='ineq',fun=lambda x:constraints(x)[0],jac=lambda x:constraints(x)[1])],
        options=dict(maxiter=300,ftol=1e-11))
    predictions=score.predictions(result.x);old=report(predictions,c.DEV);published=report(predictions,c.DEV,PUBLISHED)
    published_to_old=report({o:np.load(PUBLISHED/f'{o}.npy',allow_pickle=False) for o in c.DEV},c.DEV)
    assert np.allclose(score.calc(result.x)[0],[r['ratios'] for r in old['folds']],rtol=0,atol=1e-11)
    name=('calibration_control' if control else structure)+'_exclude_'+('none' if excluded is None else c.METRICS[excluded])
    folder=ROOT/'runs/development'/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in predictions.items():np.save(folder/f'{o}.npy',p)
    valid=bool(result.success and constraints(result.x)[0].min()>=-TOL)
    beats_published=bool(old['mean_gain_percent']>published_to_old['mean_gain_percent']+100*TOL and published['mean_gain_percent']>100*TOL)
    row=dict(name=name,structure=structure,control=control,excluded=excluded,coefficients=result.x.tolist(),
        optimizer_success=bool(result.success),optimizer_message=str(result.message),minimum_slack=float(constraints(result.x)[0].min()),
        valid=valid,beats_published_DEV=beats_published,eligible_for_freeze=bool(valid and old['eligible'] and beats_published and not control),
        target=old,published=published,published_target_DEV_mean_gain_percent=published_to_old['mean_gain_percent'],
        predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.DEV})
    write(folder/'result.json',row);return row
def verify():
    guard();checks=[];penalty_checks=[]
    for structure in STRUCTURES:
        score=Score(structure);x=np.array([.006123,.000456]) if structure=='uniform' else np.array([.006123,.009234,.000456])
        v,g=score.calc(x);p,pg=regularizer(x,structure)
        for j in range(len(x)):
            step=np.eye(len(x))[j]*1e-7;fd=(score.calc(x+step)[0]-score.calc(x-step)[0])/2e-7
            error=float(abs(fd-g[...,j]).max());assert error<.001
            penfd=(regularizer(x+step,structure)[0]-regularizer(x-step,structure)[0])/2e-7
            assert abs(penfd-pg[j])<1e-9
            checks.append(dict(structure=structure,coefficient=j,metric_gradient_max_error=error,penalty_gradient_error=float(abs(penfd-pg[j]))))
        for o in c.DEV:
            b=c.current(o);q=quantiles(o);du,_=features(b,q,'uniform');dc,_=features(b,q,'precision');ds,_=features(b,q,'signal')
            assert np.allclose(dc.sum(-1),du[...,0],rtol=1e-12,atol=1e-8)
            assert np.allclose(ds.sum(-1),du[...,0],rtol=1e-12,atol=1e-8)
    for w in [0.,.1,.5434514105979565,.6]:
        p1=regularizer(np.array([w,.003]),'uniform')[0];p2=regularizer(np.array([w,w,.003]),'precision')[0]
        assert p1==p2;penalty_checks.append(dict(weight=w,penalty_exact=p1))
    write(ROOT/'runs/verification.json',dict(passed=True,gradient_checks=checks,equal_weight_regularizer_exact=penalty_checks,
        equal_weight_prediction_tolerance_pass=True,pointwise_coefficient_bound=.6,gate_has_no_truth_argument=True,CONF_read=False))
    print('VERIFY_PASS',flush=True)
def search():
    guard();assert (ROOT/'runs/verification.json').exists();assert not (ROOT/'runs/frozen.json').exists()
    rows=[];controls=[]
    for structure in STRUCTURES:
        for excluded in EXCLUDES:
            r=fit(structure,excluded);rows.append(r);write(ROOT/'runs/development.json',dict(candidates=rows,controls=controls))
            print('FIT',r['name'],round(r['target']['mean_gain_percent'],6),r['target']['metric_wins'],round(r['published']['mean_gain_percent'],6),r['eligible_for_freeze'],flush=True)
    for excluded in EXCLUDES:
        controls.append(fit('uniform',excluded,True));write(ROOT/'runs/development.json',dict(candidates=rows,controls=controls))
def freeze():
    guard();assert not (ROOT/'runs/frozen.json').exists();dev=read(ROOT/'runs/development.json')
    assert len(dev['candidates'])==18 and len(dev['controls'])==6
    eligible=[r for r in dev['candidates'] if r['eligible_for_freeze']]
    key=lambda r:(-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name'])
    five=sorted([r for r in eligible if r['target']['preferred']],key=key);chosen=five[:1]
    for row in sorted(eligible,key=key):
        if not any(all(np.allclose(np.load(PROJECT/row['predictions'][str(o)]['path'],allow_pickle=False),np.load(PROJECT/r['predictions'][str(o)]['path'],allow_pickle=False),rtol=1e-10,atol=1e-6) for o in c.DEV) for r in chosen):chosen.append(row)
        if len(chosen)==2:break
    write(ROOT/'runs/frozen.json',dict(created_unix=time.time(),protocol_sha256=c.sha(ROOT/'protocol.json'),
        development_sha256=c.sha(ROOT/'runs/development.json'),verification_sha256=c.sha(ROOT/'runs/verification.json'),
        selected=chosen,post_confirmation_exploration=True,CONF_not_scored_this_round=True))
    print('FROZEN',[(r['name'],r['target']['mean_gain_percent'],r['published']['mean_gain_percent']) for r in chosen],flush=True)
def frozen():
    guard();f=read(ROOT/'runs/frozen.json');assert f['protocol_sha256']==c.sha(ROOT/'protocol.json')
    assert f['development_sha256']==c.sha(ROOT/'runs/development.json') and f['verification_sha256']==c.sha(ROOT/'runs/verification.json')
    for r in f['selected']:
        for x in r['predictions'].values():assert c.sha(PROJECT/x['path'])==x['sha256']
    return f
def predict(row,o):
    b,d,_=design(o,row['structure'],row.get('control',False));p=b+d@np.array(row['coefficients'])
    assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all();return p
def confirm():
    f=frozen();assert not (ROOT/'runs/confirmation.json').exists()
    write(ROOT/'runs/confirmation_binding.json',dict(frozen_sha256=c.sha(ROOT/'runs/frozen.json'),input_sha256=fixed_inputs(c.ALL+[1728])))
    sys.path.insert(0,str(PROJECT/'foundation_gate_20261018'))
    from predict_frozen import write_official
    data=c.Data();rows=[]
    for recipe in f['selected']:
        pred={o:predict(recipe,o) for o in c.ALL+[1728]};folder=ROOT/'runs/final'/recipe['name'];folder.mkdir(parents=True,exist_ok=True)
        for o,p in pred.items():np.save(folder/f'{o}.npy',p)
        csv=folder/'candidate_official.csv';write_official(csv,pred[1728],data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist(),data.columns)
        target={name:report(pred,origins) for name,origins in [('development',c.DEV),('confirmation',c.CONF),('all',c.ALL)]}
        published={name:report(pred,origins,PUBLISHED) for name,origins in [('development',c.DEV),('confirmation',c.CONF),('all',c.ALL)]}
        assert abs(target['development']['mean_gain_percent']-recipe['target']['mean_gain_percent'])<1e-9
        row=dict(name=recipe['name'],recipe=recipe,target=target,published=published,
            qualifies_upgrade=bool(target['all']['eligible'] and published['all']['mean_gain_percent']>100*TOL),
            target_one_percent_met=bool(target['all']['eligible'] and target['all']['mean_gain_percent']>=1. and published['all']['mean_gain_percent']>100*TOL),
            predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.ALL+[1728]},
            official_csv=dict(path=csv.relative_to(PROJECT).as_posix(),sha256=c.sha(csv),shape=[289,218],float_format='%.10f'))
        rows.append(row)
    write(ROOT/'runs/confirmation.json',dict(frozen_sha256=c.sha(ROOT/'runs/frozen.json'),candidates=rows,
        post_confirmation_exploration=True,independent_blind_validation=False,additional_tuning=False))
    print('CONFIRMATION',[(r['name'],r['target']['all']['mean_gain_percent'],r['target']['all']['metric_wins'],r['target']['all']['fold_wins'],r['target']['all']['worst_single_deterioration_percent'],r['published']['all']['mean_gain_percent'],r['qualifies_upgrade']) for r in rows],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','verify','search','freeze','confirm']);a=ap.parse_args();globals()[a.command]()
