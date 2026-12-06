"""New finite 8-expert fitter using the previously audited analytic metric engine."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
old=(PROJECT/'foundation_t0_20261018/fit_t0_fixed.py').read_text(encoding='utf-8')
prefix='''"""Eight fixed Sundial sampling experts; same published anchor and dual-reference guards."""
from pathlib import Path
import sys,os,time,argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4');sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'branch_transfer_20261018'))
import branch as shared
import run_sundial as runtime
c=shared.c;read=shared.read;write=shared.write;report=shared.report;G=shared.G
STRUCTURES=[r['name']+'_'+decision for r in read(ROOT/'protocol.json')['configs'] for decision in ['mean','median']];EXCLUDES=[None,0,1,2,3,4];TOL=1e-8
def guard():
    p,reg=runtime.guard(False)
    v=read(ROOT/'runs/model_verification.json');assert v['passed'] and v['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
    return p,reg
def expert(structure,o):
    path=ROOT/'runs/forecasts'/structure/f'{o}.npy';meta=read(path.with_suffix('.json'))
    assert meta['sha256']==c.sha(path) and meta['protocol_sha256']==c.sha(ROOT/'protocol.json') and meta['source_registration_sha256']==c.sha(ROOT/'source_registration.json') and meta['prefix_mutation']
    assert meta['pooled_samples']==384 and meta['seeds']==[42,1903,2026] and meta['project_draws_before_aggregation']
    result=np.load(path,allow_pickle=False);assert result.shape==(289,217) and np.isfinite(result).all() and (result>=0).all();return result
def direction(pub,q):return pub/(pub+1e6)*(q-pub)
def design(o,structure,control=False):
    pub=shared.array(G,o)
    return (pub,pub[...,None]) if control else (pub,np.stack([direction(pub,expert(structure,o)),pub],axis=-1))
'''
source=prefix+old[old.index('class Score('):]
source=source.replace("len(dev['candidates'])==24","len(dev['candidates'])==48")
source=source.replace("analysis_source_registration_sha256=c.sha(ROOT/'analysis_source_registration.json'),",'')
source=source.replace("assert f['analysis_source_registration_sha256']==c.sha(ROOT/'analysis_source_registration.json');",'')
compile(source,'fit_sundial.py','exec');assert not (ROOT/'fit_sundial.py').exists();(ROOT/'fit_sundial.py').write_text(source,encoding='utf-8');print('FIT_SOURCE_CREATED')
