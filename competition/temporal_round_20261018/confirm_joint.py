"""Replay fixed DEV recipes and, only after global authorization, evaluate remaining origins."""
from pathlib import Path
import argparse,sys,time
import numpy as np
import joint as j
e=j.e;t=j.t;R=j.R;P=j.P

def release():
    f=j.read(R/'joint_frozen.json');g=j.read(R/'global_frozen.json')
    assert g['joint_frozen_sha256']==j.sha(R/'joint_frozen.json')
    assert g['confirmation_authorized'] is True
    assert g['confirmation_sources'][Path(__file__).relative_to(P).as_posix()]==j.sha(Path(__file__))
    for name,h in g['files'].items():assert j.sha(P/name)==h,name
    assert f['development_sha256']==j.sha(R/'joint_development.json')
    assert f['input_binding_sha256']==j.sha(R/'joint_input_binding.json')
    return f,g

def fixed_prediction(origin,row):
    # Independent reconstruction, without an unrelated branch's release gate.
    a=e.values();g=e.load_ref(e.G,origin);pieces=[]
    for name in row['directions']:
        if name in j.SHAPE:
            cfg=next(c for c in e.CONFIGS if c['name']==name);dd=e.delta_for(a,origin,g,cfg)
        else:
            cfg=next((c for c in t.configs() if c['name']==name),None)
            if name=='raw5_control':
                path=t.SMALL/f'{origin}.npy';meta=t.read(path.with_suffix('.json'))
                assert meta['sha256']==j.sha(path)
                point=np.load(path,allow_pickle=False)[:,4,:288].T;k=1
            else:
                assert cfg is not None
                path=t.ROOT/'runs/forecasts'/name/f'{origin}.npy';meta=t.read(path.with_suffix('.json'))
                assert meta['sha256']==j.sha(path)
                assert meta['protocol_sha256']==j.sha(t.ROOT/'protocol.json')
                assert meta['source_registration_sha256']==j.sha(t.ROOT/'source_registration.json')
                assert meta['native_sha256']==j.sha(P/meta['native_path'])
                point=np.load(path,allow_pickle=False);k=cfg['block']
            dd=t.direction(g,point,k)
        assert np.isfinite(dd).all() and (np.abs(dd)<=.5*g+1e-8).all()
        pieces.append(dd)
    x=np.array(row['coefficients']);assert len(x)==len(pieces)+1
    assert (x[:-1]>=-e.TOL).all() and x[:-1].sum()<=.3+e.TOL and abs(x[-1])<=.005+e.TOL
    # Match the registered million-unit calculation, not a rounding-modified recipe.
    d=np.stack(pieces+[g],-1)/1e6;p=(g/1e6+d@x)*1e6
    assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
    return p

def independent_report(pred,origins,folder):
    a=e.values();ratios=[]
    for o in origins:
        y=a[o:o+289];p=pred[o];b=e.load_ref(folder,o)
        def calc(q):
            ae=np.abs(q-y);re=100*ae/y
            return np.array([np.mean(ae),np.linalg.norm(q-y)/np.sqrt(y.size),np.mean(re),
                np.mean(re[y>=300000]),np.mean(re[y>=1000000])])
        ratios.append(calc(p)/calc(b))
    ratios=np.stack(ratios);mean=ratios.mean(0)
    eligible=bool(mean.mean()<1-e.TOL and (mean<1-e.TOL).sum()>=4 and
        (ratios.mean(1)<1-e.TOL).sum()>len(origins)/2 and ratios.max()<=1.02+e.TOL)
    return dict(ratios=ratios.tolist(),mean_gain_percent=float(100*(1-ratios.mean())),
        metric_gain_percent=dict(zip(e.KEYS,(100*(1-mean)).tolist())),metric_wins=int((mean<1-e.TOL).sum()),
        fold_wins=int((ratios.mean(1)<1-e.TOL).sum()),eligible=eligible,
        worst_single_deterioration_percent=float(max(0,100*(ratios.max()-1))))

def audit_development():
    j.guard();d=j.read(R/'joint_development.json');f=j.read(R/'joint_frozen.json')
    assert len(d['rows'])==54 and len({r['name'] for r in d['rows']})==54
    assert f['development_sha256']==j.sha(R/'joint_development.json')
    for name,h in j.read(R/'joint_input_binding.json')['files'].items():assert j.sha(P/name)==h
    max_pred=0.;max_ratio=0.
    for row in d['rows']:
        pred={o:fixed_prediction(o,row) for o in e.DEV}
        for o,p in pred.items():
            record=row['predictions'][str(o)];path=P/record['path'];assert j.sha(path)==record['sha256']
            delta=float(abs(p-np.load(path,allow_pickle=False)).max());max_pred=max(max_pred,delta)
            assert delta<1e-7
        for ref,folder in [('published',e.G),('target',e.B)]:
            r=independent_report(pred,e.DEV,folder);saved=row[ref]
            diff=float(abs(np.array(r['ratios'])-np.array([v['ratios'] for v in saved['folds']])).max())
            assert diff<1e-12;max_ratio=max(max_ratio,diff);assert r['eligible']==saved['eligible']
        assert row['eligible']==bool(row['feasible'] and row['directions'] and row['published']['eligible'] and row['target']['eligible'])
    for row in f['selected']:assert row in d['rows'] and row['eligible']
    j.write(R/'joint_development_audit.json',dict(passed=True,rows=54,prediction_replays=162,
        max_prediction_difference=max_pred,max_ratio_difference=max_ratio,CONF_read=False,
        audit_source_sha256=j.sha(Path(__file__)),frozen_sha256=j.sha(R/'joint_frozen.json')))
    print('JOINT_AUDIT_PASS',max_pred,max_ratio)

def confirm():
    j.guard();f,global_frozen=release();assert j.read(R/'joint_development_audit.json')['passed']
    paths=[folder/f'{o}.npy' for folder in [e.G,e.B] for o in e.ALL+[1728]]
    for row in f['selected']:
        for name in row['directions']:
            if name in j.SHAPE:continue
            folder=t.SMALL if name=='raw5_control' else t.ROOT/'runs/forecasts'/name
            for o in e.ALL+[1728]:
                path=folder/f'{o}.npy';paths.extend([path,path.with_suffix('.json')])
    j.write(R/'joint_confirmation_binding.json',dict(global_frozen_sha256=j.sha(R/'global_frozen.json'),
        joint_frozen_sha256=j.sha(R/'joint_frozen.json'),files={p.relative_to(P).as_posix():j.sha(p) for p in paths}))
    sys.path.insert(0,str(P/'foundation_gate_20261018'));from predict_frozen import write_official
    data=t.c.Data();rows=[]
    for recipe in f['selected']:
        pred={o:fixed_prediction(o,recipe) for o in e.ALL+[1728]};folder=R/'runs/joint_final'/recipe['name'];folder.mkdir(parents=True,exist_ok=True)
        files={}
        for o,p in pred.items():
            if o in e.DEV:
                np.testing.assert_allclose(p,np.load(P/recipe['predictions'][str(o)]['path']),rtol=0,atol=1e-7)
            path=folder/f'{o}.npy';assert not path.exists();np.save(path,p)
            files[str(o)]=dict(path=path.relative_to(P).as_posix(),sha256=j.sha(path))
        csv=folder/'candidate_official.csv';assert not csv.exists()
        write_official(csv,pred[1728],data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist(),data.columns)
        summaries={ref:{stage:independent_report(pred,origins,base) for stage,origins in [('development',e.DEV),('confirmation',e.CONF),('all',e.ALL)]}
            for ref,base in [('published',e.G),('target',e.B)]}
        ok=all(summaries[ref]['all']['eligible'] for ref in summaries)
        rows.append(dict(name=recipe['name'],recipe=recipe,**summaries,qualifies_upgrade=ok,
            one_percent_met=bool(ok and summaries['target']['all']['mean_gain_percent']>=1),files=files,
            official_csv=dict(path=csv.relative_to(P).as_posix(),sha256=j.sha(csv))))
        print('JOINT_CONFIRM',recipe['name'],summaries['published']['all']['mean_gain_percent'],
              summaries['published']['all']['metric_wins'],ok,flush=True)
    j.write(R/'joint_confirmation.json',dict(rows=rows,retained=next((r['name'] for r in rows if r['qualifies_upgrade']),None),
        global_frozen_sha256=j.sha(R/'global_frozen.json'),joint_frozen_sha256=j.sha(R/'joint_frozen.json'),
        exploratory_historical=True,independent_blind_test=False,no_refitting=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['audit_development','confirm']);args=p.parse_args();globals()[args.mode]()
