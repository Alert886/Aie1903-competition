"""Independent DEV-only audit shared by reliability, complementary and joint branches."""
from pathlib import Path
import argparse,importlib.util,hashlib,sys
from functools import lru_cache
import numpy as np
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(P/'mechanism_round_20261020'))
import evaluation as ev
PROJECTS=['subspace_reliability_20261020','complementary_groups_20261020','mechanism_joint_20261020']
OLD=P/'foundation_subspace_20261020'
ANCHOR=P/'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE'
SEEDS=[42,1903,2026]
def module(project):
    spec=importlib.util.spec_from_file_location('_independent_'+project,P/project/'common.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
@lru_cache(None)
def point(project,method,o):
    root=P/project;path=root/f'runs/native/{method}/{o}.npy';meta=ev.read(path.with_suffix('.json'))
    assert ev.sha(path)==meta['sha256']
    assert meta['source_registration_sha256']==ev.sha(root/'source_registration.json')
    a=np.load(path,allow_pickle=False)
    assert a.shape==(9,217,289) and np.isfinite(a).all()
    return np.maximum(a[4].T.astype(float),0)
@lru_cache(None)
def anchors(o):
    g=ev.load(ev.BASE/f'{o}.npy');b=ev.load(ANCHOR/f'{o}.npy')
    joint=point(OLD.name,'joint',o)
    members=np.stack([point(OLD.name,f'matched_s{s}',o) for s in SEEDS])
    old=np.clip(b/(b+1e6)*(members.mean(0)-joint),-.5*b,.5*b)
    np.testing.assert_array_equal(b+np.stack([old,b],-1)@np.array([.6,-.005]),g)
    return g,b,joint,members,old
def dense_lowpass(values,k):
    h=len(values);n=np.arange(h)[:,None];j=np.arange(k+1)[None,:]
    basis=np.sqrt(2/h)*np.cos(np.pi/h*(n+.5)*j);basis[:,0]=1/np.sqrt(h)
    return basis@(basis.T@values)
@lru_cache(None)
def independent_direction(project,method,o):
    g,b,joint,members,old=anchors(o);load=b/(b+1e6)
    if project==PROJECTS[0]:
        delta=members-joint;mean=delta.mean(0)
        # Explicit sample variance, not the implementation's np.var call.
        variance=np.sum((delta-mean)**2,axis=0)/(3-1)/3
        signal=mean**2/(mean**2+variance+(.02*b)**2+1)
        if method=='signal_gate':target=mean*signal
        elif method=='agreement_gate':target=mean*(abs(np.sign(delta).sum(0)/3)**2)
        elif method=='dct12':target=dense_lowpass(mean,12)
        elif method=='dct24':target=dense_lowpass(mean,24)
        elif method=='signal_dct12':target=dense_lowpass(mean*signal,12)
        elif method=='uniform_shrink':target=np.zeros_like(mean)
        elif method=='uniform_boost':target=2*mean
        else:raise ValueError(method)
        new=.6*np.clip(load*target,-.5*b,.5*b)
        return np.clip(new-.6*old,-.5*g,.5*g)
    if project==PROJECTS[1]:
        newmean=np.stack([members[0],*[point(project,f'{method}_s{s}',o) for s in SEEDS[1:]]]).mean(0)
        new=np.clip(load*(newmean-joint),-.5*b,.5*b)
        return np.clip(.6*(new-old),-.5*g,.5*g)
    raise ValueError(project)
def independent_design(project,method,o,control):
    g=anchors(o)[0]
    if project==PROJECTS[2]:
        boost=independent_direction(PROJECTS[0],'uniform_boost',o)
        if control:return g,np.stack([boost,g],-1)
        complement=independent_direction(PROJECTS[1],'complement',o)
        huber_path=P/f'fusion_huber_decision_20261020/runs/directions/local_iqr_huber/{o}.npy'
        huber=np.load(huber_path,allow_pickle=False)
        return g,np.stack([complement,huber,boost,g],-1)
    if control:return g,g[...,None]
    return g,np.stack([independent_direction(project,method,o),g],-1)

def complementary_causality(c):
    values=ev.Data().values;checks=[]
    for o in ev.DEV:
        labels,optimization=c.groups(values,o)
        record=ev.read(c.ROOT/f'runs/groups/{o}.json')
        x=np.ascontiguousarray(values[o-576:o].T,dtype=np.float32)
        assert hashlib.sha256(x.tobytes()).hexdigest()==record['input_sha256']
        assert record['source_registration_sha256']==ev.sha(c.ROOT/'source_registration.json')
        poison=values.copy();poison[o:]=1e12
        for changed in [c.groups(poison,o)[0],c.groups(values[:o],o)[0]]:
            for name,a in labels.items():
                np.testing.assert_array_equal(a,changed[name])
                np.testing.assert_array_equal(a,record['labels'][name])
        ward=c.prior.groups(values,o)['ward4'];first=ward[np.random.default_rng(42).permutation(217)]
        costs=[]
        for family in ['complement','sham']:
            previous=(first[:,None]==first[None,:]).astype(int);np.fill_diagonal(previous,0)
            for seed in SEEDS[1:]:
                name=f'{family}_s{seed}';a=labels[name]
                start=ward[np.random.default_rng(seed).permutation(217)]
                before=int(np.triu((start[:,None]==start[None,:])*previous,1).sum())
                after=int(np.triu((a[:,None]==a[None,:])*previous,1).sum())
                np.testing.assert_array_equal(np.bincount(a),np.bincount(ward))
                assert before==record['optimization'][name]['before']
                assert after==record['optimization'][name]['after']
                assert optimization[name]==record['optimization'][name]
                if family=='complement':assert after<=before
                previous+=(a[:,None]==a[None,:]);np.fill_diagonal(previous,0)
                point(c.ROOT.name,name,o)
                costs.append(dict(method=name,before=before,after=after,sizes_preserved=True))
        checks.append(dict(origin=o,prefix_and_future_poison_exact=True,recorded_inputs_and_groups_exact=True,costs=costs))
    runtime=ev.read(c.ROOT/'runs/native_verification.json')
    assert runtime['passed'] and runtime['reload_max_abs']==0 and runtime['CONF_read'] is False
    assert runtime['source_registration_sha256']==ev.sha(c.ROOT/'source_registration.json')
    for row in runtime['checks']:
        for key in ['future_poison','prefix','label_renaming','other_group_intervention']:assert row[key]==0
    return dict(DEV_checks=checks,recorded_GPU_reload_and_intervention_exact=True,
                GPU_reexecuted_by_this_audit=False,native_arrays=12)

def audit_project(project):
    root=P/project;c=module(project);c.guard()
    initial_hashes={path:h for path,h in ev.read(root/'source_registration.json')['sources'].items()}
    development=ev.read(root/'runs/development.json');attribution=ev.read(root/'runs/attribution.json')
    frozen=ev.read(root/'runs/frozen.json')
    expected={PROJECTS[0]:48,PROJECTS[1]:18,PROJECTS[2]:12}[project]
    assert development['total_fits']==expected
    assert len(development['rows'])+len(development['controls'])==expected
    assert frozen['development_sha256']==ev.sha(root/'runs/development.json')
    assert frozen['protocol_sha256']==ev.sha(root/'protocol.json')
    assert frozen['source_registration_sha256']==ev.sha(root/'source_registration.json')
    assert frozen['CONF_read'] is False and not (root/'runs/confirmation.json').exists()
    rows=[];eligible=[];max_prediction=max_ratio=max_direction=0.
    controls=[x for x in development['rows']+development['controls']
              if (x['control'] or (project==PROJECTS[0] and x['method']=='uniform_shrink')) and x['current']['eligible']]
    control_gain=max([0.]+[x['current']['mean_gain_percent'] for x in controls])
    assert control_gain==attribution['control_gain_percent']
    for row in development['rows']+development['controls']:
        coef=np.array(row['coefficients']);pred={}
        for o in ev.DEV:
            g,design=independent_design(project,row['method'],o,row['control'])
            _,implementation=c.design(o,row['method'],row['control'])
            difference=float(abs(design-implementation).max());max_direction=max(max_direction,difference)
            np.testing.assert_allclose(design,implementation,rtol=1e-12,atol=1e-6)
            assert (abs(design[...,:-1])<=.5*g[...,None]+1e-8).all()
            p=g+design@coef;record=row['predictions'][str(o)]
            assert ev.sha(P/record['path'])==record['sha256']
            saved=ev.load(P/record['path'])
            err=float(abs(p-saved).max());max_prediction=max(max_prediction,err)
            np.testing.assert_allclose(p,saved,rtol=1e-12,atol=1e-6)
            pred[o]=p
        report=ev.evaluate(pred)
        error=float(abs(np.array(report['ratios'])-np.array(row['current']['ratios'])).max())
        assert error<1e-12;max_ratio=max(max_ratio,error)
        rr=np.array(report['ratios']);protected=[i for i in range(5) if i!=row['excluded']]
        bounded=np.isfinite(coef).all() and abs(coef[-1])<=.005+1e-12
        if project==PROJECTS[2]:
            bounded=bounded and (coef[:-1]>=0).all() and coef[:-1].sum()<=1+1e-12
            slack=min((1.02-rr).min(),(1-rr.mean(0)[protected]).min(),1-coef[:-1].sum())
        else:
            bounded=bounded and (row['control'] or 0<=coef[0]<=1+1e-12)
            slack=min((1.02-rr).min(),(1-rr.mean(0)[protected]).min())
        feasible=bool(bounded and slack>=-1e-8)
        preliminary=bool(not row['control'] and row['method'] in c.MAIN and feasible and report['eligible'])
        assert feasible==row['feasible'] and preliminary==row['eligible_for_freeze']
        final=preliminary and report['mean_gain_percent']>control_gain+1e-7
        if not row['control']:
            attr=next(x for x in attribution['rows'] if x['name']==row['name'])
            assert attr['eligible_for_freeze']==final
            if final:eligible.append(attr)
        rows.append(dict(name=row['name'],feasible=feasible,preliminary=preliminary,
                         eligible_after_attribution=bool(final),current=report))
    key=lambda r:(r['current']['metric_wins']!=5,-round(r['current']['mean_gain_percent'],7),
                  sum(x*x for x in r['coefficients']),r['name'])
    selected=[]
    for row in sorted(eligible,key=key):
        if any(x['method']==row['method'] and np.allclose(row['coefficients'],x['coefficients'],rtol=1e-9,atol=1e-10) for x in selected):continue
        selected.append(row)
        if len(selected)==(1 if project==PROJECTS[2] else 2):break
    assert [x['name'] for x in selected]==[x['name'] for x in frozen['selected']]
    causality=complementary_causality(c) if project==PROJECTS[1] else None
    for path,h in initial_hashes.items():assert ev.sha(P/path)==h,path
    result=dict(passed=True,project=project,fit_count=expected,replayed_predictions=expected*3,
        maximum_prediction_difference=max_prediction,maximum_ratio_difference=max_ratio,
        maximum_independent_direction_difference=max_direction,
        direction_note='DCT checked with an independent dense cosine basis; floating differences <=1e-6 traffic units allowed, scores <=1e-12.',
        selected=[x['name'] for x in selected],rows=rows,causality=causality,
        source_sha256=ev.sha(Path(__file__)),frozen_sha256=ev.sha(root/'runs/frozen.json'),
        registered_source_unchanged=True,no_CONF_read=True,no_new_fits=True)
    ev.write(root/'audit.json',result)
    print('INDEPENDENT_AUDIT_PASS',project,expected,max_prediction,max_ratio,max_direction,flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project',choices=PROJECTS,default=PROJECTS[0])
    parser.add_argument('--all',action='store_true');args=parser.parse_args()
    for project in PROJECTS if args.all else [args.project]:audit_project(project)
