"""Fixed recipe confirmation. Requires parent release; no new model selection."""
from pathlib import Path
import argparse
import numpy as np
import bag_core as b

def release():
    rel=b.read(b.ROOT/'confirmation_release.json')
    path=b.P/rel['global_path'];assert b.sha(path)==rel['global_sha256']
    g=b.read(path);assert g['confirmation_authorized'] is True
    for name,digest in g['files'].items():assert b.sha(b.P/name)==digest,name
    for name in ['confirm.py','confirm_native.py']:
        path=b.ROOT/name;assert g['files'][path.relative_to(b.P).as_posix()]==b.sha(path)
    assert g['files'][(b.ROOT/'runs/frozen.json').relative_to(b.P).as_posix()]==b.sha(b.ROOT/'runs/frozen.json')
    return rel,g

def load_native(o):
    path=b.ROOT/'runs/future_native'/f'{o}.npy'
    if path.exists():
        meta=b.read(path.with_suffix('.json'));assert b.sha(path)==meta['sha256']
        assert meta['native_source_sha256']==b.sha(b.ROOT/'confirm_native.py')
        assert meta['protocol_sha256']==b.sha(b.ROOT/'protocol.json')
    else:
        path=b.base.OLD/'runs/native'/f'{o}.npy';meta=b.read(path.with_suffix('.json'))
        assert b.sha(path)==meta['sha256'] and meta['protocol_sha256']==b.sha(b.base.OLD/'protocol.json')
        assert meta['source_registration_sha256']==b.sha(b.base.OLD/'source_registration.json')
    a=np.load(path,allow_pickle=False).astype(float);assert a.shape==(9,217,289) and np.isfinite(a).all()
    return np.sort(np.maximum(a,1.),axis=0)

def derive(o,methods=None,persist=False):
    methods=b.MAIN if methods is None else methods
    values=b.ev.Data().values;us=[];events=[]
    for m in b.base.memory_origins(o):
        assert m+289<=o
        u=b.base.pit(load_native(m),values[m:m+289].T);ix=(o-m+np.arange(289))%288
        us.append(u[:,ix]);events.append((m+ix[None,:])*217+np.arange(217)[:,None])
    u=np.concatenate(us);events=np.concatenate(events);q=load_native(o);ids=b.banks(len(u),o)
    points=np.empty((5,289,217));prior=np.empty((289,217));pooled=np.empty((289,217))
    for c in range(217):
        pv=b.base.inverse(q[:,c],np.broadcast_to(b.base.PRIOR[:,None],(99,289)));pw=np.full_like(pv,1/99)
        prior[:,c]=b.base.point(pv,pw,True)
        for s in range(5):
            select=ids[s,c];w=b.base.inverse_multiplicity(events[select]);w/=w.sum(0)
            v=b.base.inverse(q[:,c],u[select])
            points[s,:,c]=b.base.point(np.concatenate([pv,v]),np.concatenate([.5*pw,.5*w]),True)
        if 'distribution_bag' in methods:
            select=ids[:,c].reshape(-1);w=b.base.inverse_multiplicity(events[select]);w/=w.sum(0)
            v=b.base.inverse(q[:,c],u[select])
            pooled[:,c]=b.base.point(np.concatenate([pv,v]),np.concatenate([.5*pw,.5*w]),True)
    out={'point_bag':points.mean(0)}
    if 'distribution_bag' in methods:out['distribution_bag']=pooled
    if persist:
        for name,a in {**out,'prior':prior}.items():
            path=b.ROOT/'runs/future_points'/name/f'{o}.npy';assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);np.save(path,a)
        for seed,a in zip(b.SEEDS,points):
            path=b.ROOT/'runs/future_seeds'/str(seed)/f'{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,a)
        path=b.ROOT/'runs/future_banks'/f'{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,ids)
    return out,prior

def verify_dev():
    b.guard();checks=[]
    for o in b.DEV:
        points,prior=derive(o)
        np.testing.assert_array_equal(prior,b.ev.load(b.PIT/'runs/experts/prior_mape'/f'{o}.npy'))
        for method in b.MAIN:np.testing.assert_array_equal(points[method],b.ev.load(b.ROOT/'runs/experts'/method/f'{o}.npy'))
        checks.append(dict(origin=o,max_abs=0.));print('CONFIRM_DRIVER_DEV',o,flush=True)
    b.write(b.ROOT/'runs/confirmation_driver_verification.json',dict(passed=True,checks=checks,
        source_sha256=b.sha(Path(__file__)),native_source_sha256=b.sha(b.ROOT/'confirm_native.py'),no_CONF_read=True))

def confirm():
    rel,_=release();b.guard();f=b.read(b.ROOT/'runs/frozen.json');assert f['selected']
    check=b.read(b.ROOT/'runs/confirmation_driver_verification.json')
    assert check['passed'] and check['source_sha256']==b.sha(Path(__file__))
    assert b.read(b.ROOT/'runs/future_native_verification.json')['passed']
    methods=sorted({r['method'] for r in f['selected']});future={}
    for o in b.CONF+[1728]:
        future[o]=derive(o,methods,persist=True);print('CONFIRM_POINTS',o,flush=True)
    rows=[];data=b.ev.Data()
    for row in f['selected']:
        pred={}
        for o in b.DEV:
            rec=row['predictions'][str(o)];assert b.sha(b.P/rec['path'])==rec['sha256'];pred[o]=b.ev.load(b.P/rec['path'])
        for o in b.CONF+[1728]:
            points,prior=future[o];g=b.ev.load(b.G/f'{o}.npy')
            d=np.clip(g/(g+1e6)*(points[row['method']]-prior),-.5*g,.5*g)
            pred[o]=g+np.stack([d,g],-1)@np.array(row['coefficients'])
        folder=b.ROOT/'runs/final'/row['name'];folder.mkdir(parents=True,exist_ok=True);records={}
        for o,a in pred.items():
            assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
            path=folder/f'{o}.npy';assert not path.exists();np.save(path,a)
            records[str(o)]=dict(path=path.relative_to(b.P).as_posix(),sha256=b.sha(path))
        import pandas as pd
        df=pd.DataFrame(pred[1728],columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S'))
        csv=folder/'candidate_official.csv';df.to_csv(csv,index=False,float_format='%.10f')
        reports={ref:{stage:b.ev.evaluate(pred,origins,reference=path) for stage,origins in [('development',b.DEV),('confirmation',b.CONF),('all',b.ev.ALL)]}
                 for ref,path in [('current',b.G),('target',b.TARGET)]}
        qualifies=bool(reports['current']['all']['eligible'] and max(np.array(reports['target']['all']['ratios']).ravel())<=1.02+b.TOL)
        rows.append(dict(name=row['name'],recipe=row,**reports,qualifies_upgrade=qualifies,
            goal_met=bool(qualifies and reports['target']['all']['mean_gain_percent']>=1),
            predictions=records,official_csv=dict(path=csv.relative_to(b.P).as_posix(),sha256=b.sha(csv),shape=[289,218])))
    b.write(b.ROOT/'runs/confirmation.json',dict(candidates=rows,frozen_sha256=b.sha(b.ROOT/'runs/frozen.json'),
        release=rel,historical_exploration=True,additional_tuning=False,selection_by_parent_global_order=True))
    print('CONFIRMED',[(r['name'],r['current']['all']['mean_gain_percent'],r['target']['all']['mean_gain_percent'],r['qualifies_upgrade']) for r in rows],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['verify_dev','confirm']);globals()[ap.parse_args().command]()
