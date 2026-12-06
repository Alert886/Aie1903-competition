"""Independent parameter replay and canonical scoring; confirmation requires global freeze."""
from pathlib import Path
import argparse,sys
import numpy as np
import pandas as pd
import loadshape as m
e=m.e;R=m.R;P=m.P
sys.path.insert(0,str(P/'lstm_scratch'));from lstm_lab.core import Data,metrics
GLOBAL=P/'calibration_round_20261018/global_frozen.json'

def replay(o,row):
    a=e.values();g=e.load_ref(m.G,o)
    if row['group']=='global_shape':weights=np.ones(g.shape+(1,))
    else:
        s=1/(1+(np.array([300000.,1000000.])[None,None,:]/np.maximum(g[...,None],1e-30))**4)
        weights=np.stack([1-s[...,0],s[...,0]-s[...,1],s[...,1]],-1)
    parts=[]
    if row['group']!='load_calibration':
        for mode in m.MODES:
            delta=e.shape_delta(a[o-288:o],g,mode)
            parts.extend(delta*weights[...,i] for i in range(weights.shape[-1]))
    parts.extend(g*weights[...,i] for i in range(weights.shape[-1]))
    x=np.asarray(row['coefficients']);k=row['nshape']
    assert (x[:k]>=-e.TOL).all() and x[:k].sum()<=.3+e.TOL and (abs(x[k:])<=.005+e.TOL).all()
    p=(g/1e6+np.stack(parts,-1)/1e6@x)*1e6
    assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
    return p

def report(pred,origins,folder):
    a=e.values();rat=[]
    for o in origins:
        y=a[o:o+289];x=metrics(y,pred[o]);b=metrics(y,e.load_ref(folder,o));rat.append([x[k]/b[k] for k in e.KEYS])
    rr=np.array(rat);means=rr.mean(0)
    return dict(ratios=rr.tolist(),mean_gain_percent=float(100*(1-rr.mean())),metric_gain_percent=dict(zip(e.KEYS,(100*(1-means)).tolist())),
        metric_wins=int((means<1-e.TOL).sum()),fold_wins=int((rr.mean(1)<1-e.TOL).sum()),
        worst_single_deterioration_percent=float(max(0,100*(rr.max()-1))),
        eligible=bool(means.mean()<1-e.TOL and (means<1-e.TOL).sum()>=4 and (rr.mean(1)<1-e.TOL).sum()>len(origins)/2 and rr.max()<=1.02+e.TOL))

def audit_development(check=False):
    m.guard();dev=e.read(R/'development.json');f=e.read(R/'frozen.json')
    assert f['development_sha256']==e.sha(R/'development.json');assert len(dev['rows'])==36
    maxdiff=0.;maxratio=0.
    for row in dev['rows']:
        pred={o:replay(o,row) for o in e.DEV}
        for o,p in pred.items():
            r=row['predictions'][str(o)];path=P/r['path'];assert e.sha(path)==r['sha256']
            diff=float(abs(p-np.load(path,allow_pickle=False)).max());maxdiff=max(maxdiff,diff);assert diff<1e-7
        for key,folder in [('current',m.G),('target',e.B)]:
            r=report(pred,e.DEV,folder);err=float(abs(np.array(r['ratios'])-np.array(row[key]['ratios'])).max());assert err<1e-12
            maxratio=max(maxratio,err);assert r['eligible']==row[key]['eligible']
        assert row['eligible']==bool(row['feasible'] and row['current']['eligible'] and row['target']['eligible'])
    assert all(row in dev['rows'] and row['eligible'] for row in f['selected'])
    result=dict(passed=True,rows=36,replays=108,max_prediction_difference=maxdiff,max_ratio_difference=maxratio,
        source_sha256=e.sha(Path(__file__)),frozen_sha256=e.sha(R/'frozen.json'),CONF_read=False)
    if check:assert e.read(R/'development_audit.json')==result
    else:e.write(R/'development_audit.json',result)
    print('DEVELOPMENT_AUDIT_PASS',maxdiff,maxratio)

def release():
    m.guard();gf=e.read(GLOBAL);assert gf['confirmation_authorized'] is True
    for name,h in gf['files'].items():assert e.sha(P/name)==h,name
    assert gf['files'][Path(__file__).resolve().relative_to(P).as_posix()]==e.sha(Path(__file__))
    assert gf['files'][(R/'frozen.json').relative_to(P).as_posix()]==e.sha(R/'frozen.json')
    return gf

def confirm():
    release();assert e.read(R/'development_audit.json')['passed'];f=e.read(R/'frozen.json');rows=[];data=Data()
    sys.path.insert(0,str(P/'foundation_gate_20261018'));from predict_frozen import write_official
    paths=[folder/f'{o}.npy' for folder in [m.G,e.B] for o in e.ALL+[1728]]
    e.write(R/'confirmation_inputs.json',dict(global_frozen_sha256=e.sha(GLOBAL),files={p.relative_to(P).as_posix():e.sha(p) for p in paths}))
    for recipe in f['selected']:
        pred={o:replay(o,recipe) for o in e.ALL+[1728]};folder=R/'runs/final'/recipe['name'];files={}
        for o,p in pred.items():
            path=folder/f'{o}.npy';assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
            files[str(o)]=dict(path=path.relative_to(P).as_posix(),sha256=e.sha(path))
        csv=folder/'candidate_official.csv';assert not csv.exists()
        write_official(csv,pred[1728],data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist(),data.columns)
        rr={key:{stage:report(pred,origins,base) for stage,origins in [('development',e.DEV),('confirmation',e.CONF),('all',e.ALL)]} for key,base in [('current',m.G),('target',e.B)]}
        ok=all(r['all']['eligible'] for r in rr.values());row=dict(name=recipe['name'],recipe=recipe,**rr,qualifies_upgrade=ok,one_percent_met=bool(ok and rr['target']['all']['mean_gain_percent']>=1),files=files,official_csv=dict(path=csv.relative_to(P).as_posix(),sha256=e.sha(csv)));rows.append(row)
        print('CONFIRM',row['name'],row['current']['all']['mean_gain_percent'],row['current']['all']['metric_wins'],ok,flush=True)
    e.write(R/'confirmation.json',dict(rows=rows,retained=next((r['name'] for r in rows if r['qualifies_upgrade']),None),frozen_sha256=e.sha(R/'frozen.json'),global_frozen_sha256=e.sha(GLOBAL),no_refitting=True,exploratory_historical=True,blind_test=False))

def audit_final(check=False):
    release();d=e.read(R/'confirmation.json');f=e.read(R/'frozen.json');data=Data();rows=[]
    for name,h in e.read(R/'confirmation_inputs.json')['files'].items():assert e.sha(P/name)==h,name
    assert d['frozen_sha256']==e.sha(R/'frozen.json') and d['global_frozen_sha256']==e.sha(GLOBAL)
    for row,recipe in zip(d['rows'],f['selected']):
        assert row['recipe']==recipe;pred={o:replay(o,recipe) for o in e.ALL+[1728]}
        for o,p in pred.items():
            rec=row['files'][str(o)];assert e.sha(P/rec['path'])==rec['sha256'];assert np.array_equal(p,np.load(P/rec['path']))
        for key,base in [('current',m.G),('target',e.B)]:
            for stage,origins in [('development',e.DEV),('confirmation',e.CONF),('all',e.ALL)]:assert report(pred,origins,base)==row[key][stage]
        assert row['qualifies_upgrade']==all(row[k]['all']['eligible'] for k in ['current','target'])
        csv=P/row['official_csv']['path'];assert e.sha(csv)==row['official_csv']['sha256'];frame=pd.read_csv(csv,float_precision='round_trip')
        assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*data.columns]
        assert frame.timestamp.tolist()==data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
        v=frame.iloc[:,1:].to_numpy(float);assert np.isfinite(v).all() and (v>=0).all();err=float(abs(v-pred[1728]).max());assert err<1e-7
        rows.append(dict(name=row['name'],prediction_max_abs=0,csv_max_abs=err,qualifies_upgrade=row['qualifies_upgrade']))
    result=dict(passed=True,rows=rows,source_sha256=e.sha(Path(__file__)),confirmation_sha256=e.sha(R/'confirmation.json'),global_frozen_sha256=e.sha(GLOBAL))
    if check:assert e.read(R/'final_audit.json')==result
    else:e.write(R/'final_audit.json',result)
    print('FINAL_AUDIT_PASS',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['audit_development','confirm','audit_final']);p.add_argument('--check',action='store_true');args=p.parse_args()
    if args.mode=='confirm':confirm()
    else:globals()[args.mode](args.check)
