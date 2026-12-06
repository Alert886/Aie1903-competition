"""DEV-only composition of already trained, original-data-only LSTM heads.

This file never trains against or loads foundation-model predictions for selection.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / 'lstm_scratch'))
from lstm_lab.core import Data, metrics, read_json, write_json, sha

DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
ALL = [576, 720, 864, 1008, 1152, 1439, 1728]
KEYS = ['MAE', 'RMSE', 'MAPE', 'M3', 'M6']
SEEDS = ['42', '1903', '2026']
BASE = 'lstm_accuracy_next/runs/final/ensemble/equal_average'
POOL = [f'lstm_accuracy_next/runs/final/member{i}/equal_average' for i in range(3)]
POOL += [f'lstm_midband_next/runs/final/member{i}/equal_average' for i in range(3)]
POOL += [f'lstm_midband_next/runs/matched_control/member{i}/equal_average' for i in range(3)]
POOL += [f'lstm_shapelevel_next/runs/final/candidate{i}/equal_average' for i in range(2)]

def arr(path, origin):
    a = np.load(PROJECT / path / f'{origin}.npy')
    assert a.shape == (289, 217) and np.isfinite(a).all() and (a >= 0).all()
    return a.astype(np.float64)

def vec(y, p):
    m = metrics(y, p)
    return np.array([m[k] for k in KEYS])

def stamp():
    return {'source': sha(__file__), 'protocol': sha(ROOT/'cache_protocol.json'),
            'core': sha(PROJECT/'lstm_scratch/lstm_lab/core.py')}

def register():
    path = ROOT/'cache_protocol.json'
    assert not path.exists(), 'Registration is immutable; use a new version.'
    inputs = {}
    audit = []
    for name in [BASE] + POOL:
        for o in DEV:
            p = PROJECT/name/f'{o}.npy'
            inputs[str(p.relative_to(PROJECT)).replace('\\','/')] = sha(p)
            seeds = [np.load(PROJECT/name.replace('/equal_average',f'/{s}')/f'{o}.npy') for s in SEEDS]
            delta = float(np.abs(arr(name,o)-np.mean(seeds,axis=0)).max())
            assert delta <= 1e-6, (name,o,delta)
            audit.append({'path':name,'origin':o,'stored_mean_max_abs':delta})
    data = Data()
    protocol = {'created_epoch':time.time(),'purpose':'Pure LSTM cached-head complementarity, not a new LSTM architecture',
      'development':DEV,'confirmation':CONF,'all_origins':ALL,'seeds_equal_average':SEEDS,
      'baseline':BASE,'pool':POOL,'input_hashes':inputs,'data_fingerprint':data.fingerprint,
      'fixed_combinations':{'alphas':[.1,.25,.5],'count':33},
      'fitted_combinations':{'heads':POOL[:3],'l2_lambdas':[0.,.03],'anchor':[.1,.2,.7],
          'constraint':'nonnegative, sum=1; every DEV fold metric ratio<=1.02; each mean metric ratio<=1',
          'objective':'mean of all 15 canonical relative errors plus lambda * squared distance from anchor','count':2},
      'selection':'Prefer all five mean metrics improve, then at least four; overall mean ratio<1; at least 2/3 fold means<1; max fold metric<=1.02. Sort by mean ratio, then worst ratio. Freeze at most 2 distinct predictions. No eligible candidate means no replacement.',
      'external_evaluation_only':{'original_target':'accuracy_seed_next/runs/objective_blend/equal_average',
          'latest_published':'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'},
      'limitations':'All origins historically exposed and overlapping. No claim of untouched holdout.',
      'stored_mean_audit':audit}
    write_json(path,protocol)
    write_json(ROOT/'runs/cache_registration.json',stamp())

def assert_registration():
    assert stamp() == read_json(ROOT/'runs/cache_registration.json')
    p = read_json(ROOT/'cache_protocol.json')
    assert Data().fingerprint == p['data_fingerprint']
    for path,h in p['input_hashes'].items(): assert sha(PROJECT/path) == h
    return p

def ratios(y,p,b): return np.array([vec(t,q)/vec(t,r) for t,q,r in zip(y,p,b)])

def describe(r):
    mean = r.mean(0)
    return {'mean_ratio':float(r.mean()),'mean_gain_percent':float((1-r.mean())*100),
      'mean_metric_gain_percent':dict(zip(KEYS,((1-mean)*100).tolist())),
      'improved_metrics':int((mean<1).sum()),'winning_windows':int((r.mean(1)<1).sum()),
      'worst_metric_regression_percent':float((r.max()-1)*100),'ratios':r.tolist()}

def select():
    protocol = assert_registration()
    assert not (ROOT/'runs/cache_frozen.json').exists()
    data = Data(); ys=[data.values[o:o+289] for o in DEV]
    base=np.stack([arr(BASE,o) for o in DEV]); pool=np.stack([[arr(p,o) for o in DEV] for p in POOL])
    bm=np.stack([vec(y,b) for y,b in zip(ys,base)])
    def evaluate(pred): return np.stack([vec(y,p) for y,p in zip(ys,pred)])/bm
    rows=[]; predictions={}
    for i,path in enumerate(POOL):
        for a in [.1,.25,.5]:
            name=f'head{i:02}_alpha{str(a).replace(".","p")}'
            pred=(1-a)*base+a*pool[i];r=evaluate(pred)
            rows.append({'id':name,'recipe':{BASE:1-a,path:a},**describe(r)})
            predictions[name]=pred
    for lam in [0.,.03]:
        def f(w):return float(evaluate(np.einsum('k,k...->...',w,pool[:3])).mean()+lam*np.square(w-np.array([.1,.2,.7])).sum())
        def g(w):
            r=evaluate(np.einsum('k,k...->...',w,pool[:3]))
            return np.r_[1.02-r.ravel(),1-r.mean(0)]
        opt=minimize(f,[.1,.2,.7],method='SLSQP',bounds=[(0,1)]*3,
            constraints=[{'type':'eq','fun':lambda w:w.sum()-1},{'type':'ineq','fun':g}],
            options={'maxiter':120,'ftol':1e-11})
        w=np.maximum(opt.x,0);w/=w.sum();pred=np.einsum('k,k...->...',w,pool[:3]);r=evaluate(pred)
        name=f'three_mean_heads_l2_{lam}'
        valid=bool(opt.success and g(w).min()>=-1e-7)
        rows.append({'id':name,'recipe':dict(zip(POOL[:3],w.tolist())),
            'optimizer':{'success':bool(opt.success),'message':str(opt.message),'valid':valid},**describe(r)})
        predictions[name]=pred
    def eligible(row):return row['mean_ratio']<1 and row['improved_metrics']>=4 and row['winning_windows']>=2 and row['worst_metric_regression_percent']<=2+1e-7 and row.get('optimizer',{}).get('valid',True)
    ranked=sorted([r for r in rows if eligible(r)],key=lambda r:(r['improved_metrics']!=5,r['mean_ratio'],r['worst_metric_regression_percent']))
    chosen=[]
    for r in ranked:
        if all(not np.allclose(predictions[r['id']],predictions[c['id']],rtol=0,atol=1e-6) for c in chosen): chosen.append(r)
        if len(chosen)==2:break
    freeze={'registered':stamp(),'development_only':True,'candidates':chosen,'ranking':[r['id'] for r in ranked]}
    write_json(ROOT/'runs/cache_all_dev_results.json',rows)
    for r in chosen:
        for o,p in zip(DEV,predictions[r['id']]):
            dst=ROOT/f'runs/cache_final/{r["id"]}/{o}.npy';dst.parent.mkdir(parents=True,exist_ok=True);np.save(dst,p)
    write_json(ROOT/'runs/cache_frozen.json',freeze)
    print(json.dumps({'count':len(rows),'eligible':len(ranked),'frozen':chosen},ensure_ascii=False,indent=2))

def confirm():
    protocol=assert_registration();frozen=read_json(ROOT/'runs/cache_frozen.json');assert frozen['registered']==stamp()
    assert not (ROOT/'runs/cache_confirmation.json').exists()
    data=Data();reports=[]
    for candidate in frozen['candidates']:
        name=candidate['id'];preds=[]
        for o in ALL:
            pred=sum(w*arr(p,o) for p,w in candidate['recipe'].items())
            path=ROOT/f'runs/cache_final/{name}/{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,pred)
            if o<1728:preds.append(pred)
        origins=ALL[:-1];ys=[data.values[o:o+289] for o in origins]
        report={'id':name,'origins':origins,'comparisons':{}}
        for ref,path in {'pure9':BASE,**protocol['external_evaluation_only']}.items():
            report['comparisons'][ref]=describe(ratios(ys,preds,[arr(path,o) for o in origins]))
        reports.append(report)
    write_json(ROOT/'runs/cache_confirmation.json',reports)
    print(json.dumps(reports,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','select','confirm']);a=p.parse_args()
    globals()[a.mode]()
