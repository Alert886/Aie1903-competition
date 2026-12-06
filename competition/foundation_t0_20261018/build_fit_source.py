"""Create the new bounded fitter from the existing audited analytic-score implementation."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
source=(PROJECT/'foundation_toto_scale_20261018/fit_scale.py').read_text(encoding='utf-8')
prefix='''"""Four registered t0 input configurations; published anchor and dual-reference guards."""
from pathlib import Path
import sys,os,time,argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4');sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'branch_transfer_20261018'))
import branch as shared
import run_t0 as runtime
c=shared.c;read=shared.read;write=shared.write;report=shared.report;G=shared.G
STRUCTURES=[r['name'] for r in read(ROOT/'protocol.json')['configs']];EXCLUDES=[None,0,1,2,3,4];TOL=1e-8
def guard():
    p,reg=runtime.guard(False)
    v=read(ROOT/'runs/model_verification.json');assert v['passed'] and v['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
    return p,reg
def median(structure,o):
    path=ROOT/'runs/forecasts'/structure/f'{o}.npy';meta=read(path.with_suffix('.json'))
    assert meta['sha256']==c.sha(path) and meta['protocol_sha256']==c.sha(ROOT/'protocol.json') and meta['source_registration_sha256']==c.sha(ROOT/'source_registration.json') and meta['prefix_mutation'] and meta['known_calendar_only']
    raw=np.load(path,allow_pickle=False);assert raw.shape==(217,21,289)
    result=raw[:,meta['quantiles'].index(.5),:].T;assert np.isfinite(result).all() and (result>=0).all();return result
def direction(pub,q):return pub/(pub+1e6)*(q-pub)
def design(o,structure,control=False):
    pub=shared.array(G,o)
    return (pub,pub[...,None]) if control else (pub,np.stack([direction(pub,median(structure,o)),pub],axis=-1))
'''
source=prefix+source[source.index('class Score('):]
source=source.replace("        if structure=='component_replace' and not control:vals=np.r_[vals,1+x[1]-x[0]];grads=np.vstack([grads,[-1.,1.]])\n",'')
source=source.replace("    upper=1. if structure=='component_replace' else .6","    upper=.6")
start=source.index('def verify():');end=source.index('def search():',start)
verify='''def verify():
    guard();checks=[]
    for structure in STRUCTURES:
        score=Score(structure);x=np.array([.021234,.0001234]);v,g=score.calc(x);p,pg=regularizer(x)
        for j in range(2):
            step=np.eye(2)[j]*1e-7;plus=score.calc(x+step)[0];minus=score.calc(x-step)[0]
            for ref in ['target','published']:
                error=float(abs((plus[ref]-minus[ref])/2e-7-g[ref][...,j]).max());assert error<.001;checks.append(dict(structure=structure,reference=ref,coefficient=j,max_error=error))
            fd=(regularizer(x+step)[0]-regularizer(x-step)[0])/2e-7;assert abs(fd-pg[j])<1e-9
        pred=score.predictions(x)
        for ref,base in [('target',c.BASE),('published',G)]:assert np.allclose(v[ref],[r['ratios'] for r in report(pred,c.DEV,base)['folds']],rtol=0,atol=1e-11)
        for o in c.DEV:
            pub,d=design(o,structure);assert np.array_equal(direction(pub,pub),np.zeros_like(pub))
            assert np.array_equal(pub+d@np.zeros(2),pub)
            assert (pub+d@np.array([.6,-.005])>=.395*pub-1e-8).all()
    write(ROOT/'runs/verification.json',dict(passed=True,gradients=checks,canonical_metrics_consistent=True,zero_direction_when_expert_equals_anchor=True,nonnegative_bound='.395*published',prediction_no_truth_parameter=True,CONF_read=False))
    print('VERIFY_PASS',flush=True)

'''
source=source[:start]+verify+source[end:]
source=source.replace("fit('component_replace',excluded,True)","fit(STRUCTURES[0],excluded,True)")
source=source.replace("len(dev['candidates'])==12","len(dev['candidates'])==24")
old="    inputs={p.relative_to(PROJECT).as_posix():c.sha(p) for o in c.ALL+[1728] for p in [BIG/f'{o}.npy',BIG/f'{o}.json',SMALL/f'{o}.npy',SMALL/f'{o}.json',c.BASE/f'{o}.npy',G/f'{o}.npy']}"
new="    names=sorted({r['structure'] for r in f['selected']});paths=[p for o in c.ALL+[1728] for p in [c.BASE/f'{o}.npy',G/f'{o}.npy]]+[ROOT/'runs/forecasts'/name/f'{o}.{suffix}' for name in names for o in c.ALL+[1728] for suffix in ['npy','json']]\n    inputs={p.relative_to(PROJECT).as_posix():c.sha(p) for p in paths}"
assert old in source;source=source.replace(old,new)
assert not (ROOT/'fit_t0.py').exists();(ROOT/'fit_t0.py').write_text(source,encoding='utf-8')
print('FIT_SOURCE_CREATED')
