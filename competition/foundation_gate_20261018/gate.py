"""Finite observable-load gates for two fixed Toto experts; DEV freeze then CONF."""
from pathlib import Path
import argparse,hashlib,json,os,sys,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'))
import common as c
import joint as upstream
EXPERTS=[dict(family='toto',config='raw_joint_c576',quantile=.5,name='toto:raw_joint_c576:q0.5'),
         dict(family='toto',config='raw_uni_c576',quantile=.3,name='toto:raw_uni_c576:q0.3')]
TOTO=PROJECT/'foundation_toto_20261018'
EXCLUDED=[None,0,1,2,3,4]
PENALTY=.01
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):c.write_json(p,x)
def gates():
    return [dict(name='uniform',threshold=None,positive_only=False),
        *[dict(name=f'load{int(t)}_'+('positive' if positive else 'all'),threshold=t,positive_only=positive)
          for t in [3e5,1e6] for positive in [False,True]]]
def dependencies():
    return [ROOT/'gate.py',PROJECT/'innovation_20261018/joint.py',PROJECT/'innovation_20261018/common.py',
            PROJECT/'lstm_scratch/lstm_lab/core.py',TOTO/'protocol_v2.json',TOTO/'run_v2.py']
def inputs(origins):
    files={}
    for o in origins:
        for e in EXPERTS:
            p=TOTO/'runs_v2/forecasts'/e['config']/f'{o}.npy'
            for path in [p,p.with_suffix('.json')]:files[path.relative_to(PROJECT).as_posix()]=c.sha(path)
        p=c.BASE/f'{o}.npy';files[p.relative_to(PROJECT).as_posix()]=c.sha(p)
    return files
def register():
    assert not (ROOT/'protocol.json').exists()
    write(ROOT/'protocol.json',dict(created_unix=time.time(),baseline=c.BASE.relative_to(PROJECT).as_posix(),
        development=c.DEV,confirmation=c.CONF,final_origin=1728,data=c.Data().fingerprint,
        source_sha256={p.relative_to(PROJECT).as_posix():c.sha(p) for p in dependencies()},
        development_input_sha256=inputs(c.DEV),experts=EXPERTS,gates=gates(),penalty=PENALTY,
        excluded_metric_subsets=EXCLUDED,max_gate_fits=30,max_matched_control_fits=6,
        motivation='Post-confirmation exploratory follow-up after prior four-family fixed recipes failed (only2/6windows improved and maximumMAPE retreat4.46%). Earlier failure motivated observable-load gating; this is not independent blind validation.',
        previous_joint_audit_sha256=c.sha(PROJECT/'innovation_20261018/joint/audit.json'),
        formula='b=current prediction; delta=q-b. Uniform delta. Other gates g=b/(b+t),t300000or1000000. all:delta*g; positive_only:delta*g when delta>0, negative andzero deltas unchanged. g never uses futuretruth. Prediction=b+sum(weight*gate_delta)+cal*b.',
        fitting='Two independently nonnegativeweights in[0,.6],sum<=.6;cal[-.01,.01]. Mean of15DEVfoldmetric relativeerrors + .01*sum(all3coefficients_squared). SLSQP analyticgradients, maxiter250,ftol1e-10,initialzero.',
        constraints='All15DEV singlefoldmetric ratios<=1.02. Sixfixedprotected subsets:all5meanratios<=1,or each of5possible4metricmean subsets<=1.',
        selection='Validoptimizer andconstraintslack>=-1e-7; require>=4actualmetricmean improvements at1e-8ratio tolerance,positiveoverallgain>1e-6percent,>halfDEVfolds improved,maxsingle<=2percent,totalexpertweight>1e-5. Freezeatmost2:best5bymeanifavailable,thenbestmean distinct eligible prediction. Tie:lowerexpertweight,lexicographicname. ControlsarematchedDEVdiagnosticsandnotpromoted.',
        confirmation_procedure='Afterfreeze,once evaluate frozen candidates andtheir matchedcontrol onCONF andALL6; outputfinal1728CSV. Nochoosingthresholds,weightsorotherDEVrowsafterCONF. Defaultunchanged unlesscandidate meetsactualALL6retention.',
        safeguards='Nonnegative becauseg in[0,1],expertweights<=.6,andcal>=-.01. NativeTotoquantsloadedbyupstreamguardedreader. Everycandidate is289x217; same formula alloriginsincluding1439. Storedsourcesandinputscheckedonreload.',
        labels='Only DEV targets used forfit. Confirmation targets accessed only after frozen.json. Base/expertforecasts inherit their own prefix-only provenance; gate has no access to targetvalues.',
        historical_repeatedly_exposed=True,independent_blind_validation=False,GPU_used=False,no_GitHub_update=True,no_automatic_submission=True))
    write(ROOT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__,threads=4))
    print('REGISTERED',c.sha(ROOT/'protocol.json'),flush=True)
def guard():
    p=read(ROOT/'protocol.json')
    for name,h in p['source_sha256'].items():assert c.sha(PROJECT/name)==h,name
    for name,h in p['development_input_sha256'].items():assert c.sha(PROJECT/name)==h,name
    assert p['data']==c.Data().fingerprint
    return p
def direction(base,q,gate):
    delta=q-base
    if gate['threshold'] is None:return delta
    factor=base/(base+gate['threshold'])
    return np.where(delta>0,delta*factor,delta) if gate['positive_only'] else delta*factor
def predict_coefficients(gate,co,o):
    b=c.current(o);p=b*(1+co[-1])
    for e,w in zip(EXPERTS,co[:-1]):p=p+w*direction(b,upstream.prediction(e,o),gate)
    assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
    return p
class GateScore(upstream.Score):
    def __init__(self,gate,control=False):
        super().__init__([] if control else EXPERTS,c.DEV)
        if not control:
            for j,e in enumerate(EXPERTS):
                for i,o in enumerate(c.DEV):
                    self.d[i,:,j]=direction(c.current(o),upstream.prediction(e,o),gate).ravel()/1e6
        self.cached=None
def fit(gate,excluded,control=False):
    score=GateScore(gate,control);k=score.k;protected=[i for i in range(5) if i!=excluded]
    def fun(x):
        v,g=score.calc(x);return v.mean()+PENALTY*np.sum(x*x),g.mean((0,1))+2*PENALTY*x
    def cons(x):
        v,g=score.calc(x)
        return np.r_[.6-x[:-1].sum(),(1.02-v).ravel(),1-v.mean(0)[protected]],np.vstack([
            np.r_[-np.ones(k-1),0],-g.reshape(-1,k),-g.mean(0)[protected]])
    r=minimize(lambda x:fun(x)[0],np.zeros(k),jac=lambda x:fun(x)[1],method='SLSQP',
        bounds=[(0,.6)]*(k-1)+[(-.01,.01)],constraints=[dict(type='ineq',fun=lambda x:cons(x)[0],jac=lambda x:cons(x)[1])],
        options=dict(maxiter=250,ftol=1e-10))
    preds=score.predictions(r.x);report=c.report(preds,c.DEV)
    assert np.allclose(score.calc(r.x)[0],[v['ratios'] for v in report['folds']],rtol=1e-10,atol=1e-10)
    exclusion='none' if excluded is None else c.METRICS[excluded]
    name=('calibration_control' if control else gate['name'])+'_exclude_'+exclusion
    folder=ROOT/'runs/development'/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in preds.items():np.save(folder/f'{o}.npy',p)
    row=dict(name=name,gate=gate,control=control,excluded=excluded,excluded_metric=None if excluded is None else c.METRICS[excluded],
        penalty=PENALTY,coefficients=r.x.tolist(),optimizer_success=bool(r.success),optimizer_message=str(r.message),
        minimum_slack=float(cons(r.x)[0].min()),valid=bool(r.success and cons(r.x)[0].min()>=-1e-7),report=report,
        predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.DEV})
    write(folder/'result.json',row);return row
def verify_dev():
    guard();errors=[]
    b=np.array([[0.,1.,3e5,1e6]]);q=np.array([[1.,0.,4e5,8e5]])
    for g in gates():
        d=direction(b,q,g)
        if g['threshold']:
            f=b/(b+g['threshold']);expected=(q-b)*f
            if g['positive_only']:expected=np.where(q-b>0,expected,q-b)
            assert np.array_equal(d,expected)
            if g['positive_only']:assert np.array_equal(d[q-b<=0],(q-b)[q-b<=0])
        else:assert np.array_equal(d,q-b)
        s=GateScore(g);x=np.array([.006123,.009234,.000456]);v,jac=s.calc(x)
        for k in range(3):
            step=np.eye(3)[k]*1e-7;fd=(s.calc(x+step)[0]-s.calc(x-step)[0])/(2e-7)
            error=float(abs(fd-jac[...,k]).max());assert error<.001
            errors.append(dict(gate=g['name'],coefficient=k,max_gradient_error=error))
        ps=s.predictions(x)
        for o in c.DEV:assert np.allclose(ps[o],predict_coefficients(g,x,o),rtol=1e-12,atol=1e-7)
    write(ROOT/'runs/development_verification.json',dict(passed=True,gradient_checks=errors,
        positive_only_keeps_negative_exact=True,synthetic_zero_load_finite=True,rebuild_tolerance='rtol1e-12,atol1e-7',
        gate_function_has_no_target_argument=True,CONF_predictions_read=False))
    print('VERIFY_DEV_PASS',flush=True)
def search():
    guard();assert (ROOT/'runs/development_verification.json').exists();assert not (ROOT/'runs/frozen.json').exists()
    rows=[];controls=[]
    for g in gates():
        for excluded in EXCLUDED:
            row=fit(g,excluded);rows.append(row);write(ROOT/'runs/development.json',dict(candidates=rows,controls=controls))
            print('FIT',row['name'],round(row['report']['mean_gain_percent'],6),row['report']['metric_wins'],row['report']['fold_wins'],row['valid'],flush=True)
    for excluded in EXCLUDED:
        controls.append(fit(gates()[0],excluded,True));write(ROOT/'runs/development.json',dict(candidates=rows,controls=controls))
def freeze():
    p=guard();assert not (ROOT/'runs/frozen.json').exists();rows=read(ROOT/'runs/development.json');assert len(rows['candidates'])==30 and len(rows['controls'])==6
    eligible=[r for r in rows['candidates'] if r['valid'] and r['report']['eligible'] and sum(r['coefficients'][:-1])>1e-5]
    key=lambda r:(-round(r['report']['mean_gain_percent'],7),sum(r['coefficients'][:-1]),r['name'])
    five=sorted([r for r in eligible if r['report']['preferred']],key=key);chosen=five[:1]
    for r in sorted(eligible,key=key):
        if not any(all(np.allclose(np.load(PROJECT/r['predictions'][str(o)]['path'],allow_pickle=False),np.load(PROJECT/v['predictions'][str(o)]['path'],allow_pickle=False),rtol=1e-10,atol=1e-6) for o in c.DEV) for v in chosen):chosen.append(r)
        if len(chosen)==2:break
    controls={str(r['excluded']):r for r in rows['controls']}
    write(ROOT/'runs/frozen.json',dict(created_unix=time.time(),protocol_sha256=c.sha(ROOT/'protocol.json'),
        development_sha256=c.sha(ROOT/'runs/development.json'),verification_sha256=c.sha(ROOT/'runs/development_verification.json'),
        selected=chosen,matched_controls={str(r['excluded']):controls[str(r['excluded'])] for r in chosen},
        development_input_sha256=p['development_input_sha256'],post_confirmation_exploration=True,CONF_not_read_this_round=True))
    print('FROZEN',[(r['name'],r['report']['mean_gain_percent'],r['report']['metric_wins']) for r in chosen],flush=True)
def frozen():
    guard();f=read(ROOT/'runs/frozen.json');assert f['protocol_sha256']==c.sha(ROOT/'protocol.json')
    assert f['development_sha256']==c.sha(ROOT/'runs/development.json')
    assert f['verification_sha256']==c.sha(ROOT/'runs/development_verification.json')
    for row in f['selected']:
        for x in row['predictions'].values():assert c.sha(PROJECT/x['path'])==x['sha256']
    return f
def evaluate():
    f=frozen();assert not (ROOT/'runs/confirmation.json').exists()
    # Only here are this round's fixed confirmation predictions first accessed.
    write(ROOT/'runs/confirmation_input_binding.json',dict(created_unix=time.time(),frozen_sha256=c.sha(ROOT/'runs/frozen.json'),
        input_sha256=inputs(c.ALL+[1728]),no_refit=True))
    rows=[];data=c.Data();import pandas as pd
    for recipe in f['selected']:
        pred={o:predict_coefficients(recipe['gate'],np.array(recipe['coefficients']),o) for o in c.ALL+[1728]}
        folder=ROOT/'runs/final'/recipe['name'];folder.mkdir(parents=True,exist_ok=True)
        for o,p in pred.items():np.save(folder/f'{o}.npy',p)
        csv=folder/'candidate.csv';pd.DataFrame(pred[1728],columns=data.columns).to_csv(csv,index=False,float_format='%.10g')
        exported=pd.read_csv(csv);assert exported.shape==(289,217) and exported.columns.tolist()==data.columns
        assert np.isfinite(exported.to_numpy()).all() and (exported.to_numpy()>=0).all()
        control=f['matched_controls'][str(recipe['excluded'])];cal=control['coefficients'][0]
        cp={o:c.current(o)*(1+cal) for o in c.ALL}
        dev=c.report(pred,c.DEV)
        assert np.allclose([x['ratios'] for x in dev['folds']],[x['ratios'] for x in recipe['report']['folds']],rtol=1e-10,atol=1e-10)
        rows.append(dict(name=recipe['name'],recipe=recipe,development=dev,confirmation=c.report(pred,c.CONF),all=c.report(pred,c.ALL),
            matched_control=dict(coefficients=control['coefficients'],development=c.report(cp,c.DEV),confirmation=c.report(cp,c.CONF),all=c.report(cp,c.ALL)),
            predictions={str(o):dict(path=(folder/f'{o}.npy').relative_to(PROJECT).as_posix(),sha256=c.sha(folder/f'{o}.npy')) for o in c.ALL+[1728]},
            csv=dict(path=csv.relative_to(PROJECT).as_posix(),sha256=c.sha(csv),shape=[289,217])))
    write(ROOT/'runs/confirmation.json',dict(frozen_sha256=c.sha(ROOT/'runs/frozen.json'),candidates=rows,
        post_confirmation_exploration=True,independent_blind_validation=False,only_frozen_candidates_evaluated=True))
    print('CONFIRMATION',[(r['name'],r['all']['mean_gain_percent'],r['all']['metric_wins'],r['all']['fold_wins'],r['all']['worst_single_deterioration_percent'],r['all']['eligible']) for r in rows],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','verify_dev','search','freeze','evaluate']);a=p.parse_args();globals()[a.mode]()
