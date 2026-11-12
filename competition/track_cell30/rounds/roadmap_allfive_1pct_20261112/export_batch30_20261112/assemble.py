"""Single assembly function for cached-history replay and requested research export."""
import sys,json,hashlib,importlib.util,argparse
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROAD=HERE.parent
sys.path.insert(0,str(ROAD/'batch06'));import signed_teacher as prior
from common import ROOT,read,write
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weights():
    check=module('export30_original_check',ROAD/'batch30/late.py');b=check.check()
    inner=module('export25_original_check',ROAD/'batch25/late.py');a=inner.check()
    assert a.shape==(39,) and b.shape==(11,)
    return a,b
def compose(p,d25,relative,pava,scalar):
    a,b=weights();assert d25.shape==(*p.shape,39)
    d25=np.clip(d25,-.15*p[...,None],.15*p[...,None])
    difference=np.clip(pava-scalar,-.15*p[...,None],.15*p[...,None])
    rel=np.clip(relative,-.15*p[...,None],.15*p[...,None])
    d=np.clip(np.concatenate([(d25@a)[...,None],rel,difference],axis=-1),-.15*p[...,None],.15*p[...,None])
    pred=p+np.clip(d@b,-.15*p,.15*p)
    assert pred.shape==(289,30) and np.isfinite(pred).all() and (pred>=0).all()
    return pred,d
def replay():
    decode=module('export30_error_decode',ROAD/'batch29/evaluate.py').actions
    results={}
    for o in (861,1150,1439):
        p=prior.t.load_base(o)
        if o!=1439:
            with np.load(ROAD/'batch25/fit_inputs.npz') as f:d25=f[f'{o}_d'].copy()
            with np.load(ROAD/'batch29/fit_heads.npz') as f:relative=f[f'{o}_relative'].copy()
            with np.load(ROAD/'batch27/fit_heads.npz') as f:pava=f[str(o)].copy()
            with np.load(ROAD/'batch13/fit_heads.npz') as f:scalar=f[f'{o}_direct'].copy()
            with np.load(ROAD/'batch30/fit_inputs.npz') as f:old_d=f[f'{o}_d'].copy()
        else:
            with np.load(ROAD/'batch25/postfreeze/late_basis.npz') as f:d25=f['d'].copy()
            with np.load(ROAD/'batch30/trained/1439.npz') as f:relative=decode(f['relative_quantiles'],p,f['levels'],'relative')-p[...,None]
            with np.load(ROAD/'batch30/postfreeze/local_heads.npz') as f:pava=f['PAVA'].copy();scalar=f['scalar'].copy()
            with np.load(ROAD/'batch30/postfreeze/late_basis.npz') as f:old_d=f['d'].copy()
        pred,d=compose(p,d25,relative,pava,scalar);np.testing.assert_array_equal(d,old_d)
        with np.load(ROAD/'batch30/postfreeze/predictions.npz') as f:old=f[f'{o}_source'].copy()
        np.testing.assert_array_equal(pred,old)
        results[str(o)]={'basis11_bitwise_equal':True,'candidate_bitwise_equal':True,'max_abs_difference':float(np.max(abs(pred-old)))}
    a,b=weights();write(HERE/'FROZEN_WEIGHTS.json',{'theta25':a.tolist(),'theta30':b.tolist(),
        'original25freeze_sha256':sha(ROAD/'batch25/FREEZE.json'),'original30freeze_sha256':sha(ROAD/'batch30/FREEZE.json'),
        'names39':read(ROAD/'batch25/basis.json')['names'],'names11':read(ROAD/'batch30/basis.json')['names'],'outer_weights_refit':False})
    write(HERE/'HISTORICAL_REPLAY.json',{'passed':True,'cached_predictions_only_no_new_truth':True,'windows':results})
    print('All3 historical bases and saved SourceS candidates replay bitwise exactly; no new risk scoring.')
def final():
    assert read(HERE/'HISTORICAL_REPLAY.json')['passed']
    if not (HERE/'LEGACY_IDENTITY.json').exists():raise FileNotFoundError('Resolve missing formal legacy parents/identity before export')
    identity=read(HERE/'LEGACY_IDENTITY.json');assert identity['resolved']
    p=prior.t.load_base(1728)
    with np.load(HERE/'local_heads.npz') as f:cpu={k:f[k].copy() for k in f.files}
    physical=module('export30_pfn_physical',ROAD/'batch11/evaluate_fit.py').physical
    with np.load(HERE/'pfn/trained_pfn/1728_32.npz') as f:pfn,_=physical(f,p)
    decoder=module('export30_cisco_decode',ROAD/'batch23/evaluate.py').decode
    with np.load(HERE/'cisco/trained/1728.npz') as f:
        control=decoder(f['control_quantiles'],f['control_mean'],f['levels']).astype(float)
        fitted=decoder(f['fitted_quantiles'],f['fitted_mean'],f['levels']).astype(float)
    with np.load(HERE/'legacy_directions.npz') as f:legacy=[f[k].copy()[...,None] for k in ('E08','E10','E14','weekday_clock_empirical')]
    d25=np.concatenate([cpu['visible'],cpu['state'],pfn,*legacy,cpu['entity'],cpu['spatial'],control-p[...,None],fitted-control],axis=-1)
    errdecode=module('export30_relative_decode',ROAD/'batch29/evaluate.py').actions
    with np.load(HERE/'error/trained/1728.npz') as f:rel=errdecode(f['relative_quantiles'],p,f['levels'],'relative')-p[...,None]
    pred,d=compose(p,d25,rel,cpu['PAVA'],cpu['scalar'])
    np.savez_compressed(HERE/'formal_prediction.npz',prediction=pred,source=p,raw_d25=d25,basis11=d,relative=rel)
    template=pd.read_csv(ROOT/'track_cell30/rounds/second_guarded_residual_20261111/references/frozen/cell_30_test.csv')
    write(HERE/'csv_values.json',{'columns':template.columns.tolist(),'rows':[[t,*r.tolist()] for t,r in zip(template.iloc[:,0],pred)]})
    print('Formal prediction289x30 assembled; JSON ready for CSV serialization.')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['replay','final']);args=parser.parse_args()
    (replay if args.stage=='replay' else final)()
