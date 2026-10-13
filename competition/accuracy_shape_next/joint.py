"""Pre-registered combination of the independently frozen next-round experts."""
from pathlib import Path
import argparse,time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import shape as s
ROOT=s.ROOT;PARENT=s.PARENT;b=s.b

def assert_registration():
    reg=b.read(ROOT/'joint_protocol.json');parent=b.read(ROOT/'protocol.json')
    assert reg['source_sha256']==b.sha(__file__)
    assert reg['parent_protocol_sha256']==b.sha(ROOT/'protocol.json')
    assert parent['source_sha256']==b.sha(ROOT/'shape.py') and parent['data']==b.Data().fingerprint
    return reg

def register():
    assert not (ROOT/'joint_protocol.json').exists()
    b.write(ROOT/'joint_protocol.json',{'created_unix':time.time(),'source_sha256':b.sha(__file__),
        'parent_protocol_sha256':b.sha(ROOT/'protocol.json'),'baseline':s.CURRENT,
        'families':['pure','fusion','all'],'groups':[1,3,5],'objectives':['mean','weakest'],'maximum_configs':18,
        'upstream':'At most first two independently DEV-frozen candidates per pure, fusion, shape. Pure/fusion required; shape optional if none pass. Pure seed42 only. No upstream new CONF scores read before joint freeze.',
        'bounds':'Member weights [0,.4], sum<=.7 per group; five calibration coefficients [-.01,.01]; member log delta clipped +/-log(1.5).',
        'gates':'Global, three known horizon blocks (96/96/97), or five smooth predicted-load hats. Never true future load.',
        'loss':'mean five current-relative metrics or maximize smallest mean-metric gain, plus .01 coefficient mean-square penalty.',
        'constraints':'Every DEV metric mean gain>=.005%; each DEV fold metric at most1% worse than new current and old q15.',
        'selection':'Freeze maximum weakest metric (round1e-5 percentage point; tie mean), maximum mean among feasible majority improving. If no feasible retain none. No confirmation-driven retune.',
        'historical_not_blind':True,'gpu_training_hours':0})

def bind(manifest):
    reg=assert_registration();assert not (ROOT/'joint_binding.json').exists()
    items=b.read(manifest)['candidates'];assert {'pure','fusion'}<=set(x['family'] for x in items)<= {'pure','fusion','shape'}
    for family in ['pure','fusion','shape']:assert sum(x['family']==family for x in items)<=2
    for item in items:
        assert set(item['predictions'])==set(map(str,b.DEV))
        assert b.sha(PARENT/item['upstream_frozen_path'])==item['upstream_frozen_sha256']
        for info in item['predictions'].values():
            path=(PARENT/info['path']).resolve();assert path.is_relative_to(PARENT.resolve()) and b.sha(path)==info['sha256']
    b.write(ROOT/'joint_binding.json',{'candidates':items,'created_unix':time.time(),'protocol_sha256':b.sha(ROOT/'joint_protocol.json')})

def design(family,groups,o,binding=None):
    binding=binding or b.read(ROOT/'joint_binding.json');items=[x for x in binding['candidates'] if family=='all' or x['family']==family]
    base=s.current(o);hats=b.hats(base)
    gate=hats if groups==5 else np.broadcast_to(np.eye(3)[np.minimum(np.arange(289)//96,2)][:,None,:],(*base.shape,3)) if groups==3 else np.ones((*base.shape,1))
    cols=[];names=[]
    for item in items:
        info=item['predictions'][str(o)];p=PARENT/info['path'];assert b.sha(p)==info['sha256']
        a=np.load(p,allow_pickle=False);assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
        delta=np.expm1(np.log1p(base)+np.clip(np.log1p(a)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        for g in range(groups):cols.append(delta*gate[...,g]);names.append(item['name']+f'_g{g}')
    for k in range(5):cols.append(base*hats[...,k]);names.append(f'calibration{k}')
    return base,np.stack(cols,-1),names,len(items)*groups

def fit(family,groups,objective):
    fs=[design(family,groups,o) for o in b.DEV];base=np.stack([a[0] for a in fs]);d=np.stack([a[1] for a in fs]);n=d.shape[-1];mix=fs[0][3]
    y=np.stack([b.Data().values[o:o+289] for o in b.DEV]);ref=np.array([[b.metrics(y[i],base[i])[m] for m in b.METRICS] for i in range(3)])
    old=np.array([[b.metrics(y[i],s.old.load(o)['current'])[m] for m in b.METRICS] for i,o in enumerate(b.DEV)])
    factor=ref/old;scores=b.Scores(y,base,d,ref);robust=objective=='weakest';sums=np.zeros((groups,n))
    for g in range(groups):sums[g,g:mix:groups]=1
    def fun(x):
        r,j=scores(x[:n]);penalty=.01*np.mean(x[:n]**2);pg=.02*x[:n]/n
        return (-x[n]+penalty,np.r_[pg,-1.]) if robust else (r.mean()+penalty,j.mean((0,1))+pg)
    def con(x):
        r,j=scores(x[:n]);margin=x[n] if robust else .00005
        return np.r_[1-margin-r.mean(0),(1.01-r).ravel(),(1.01-r*factor).ravel(),.7-sums@x[:n]]
    def jac(x):
        r,j=scores(x[:n]);result=np.concatenate([-j.mean(0),-j.reshape(-1,n),-(j*factor[...,None]).reshape(-1,n),-sums])
        return np.column_stack([result,np.r_[-np.ones(5),np.zeros(result.shape[0]-5)]]) if robust else result
    opt=minimize(fun,np.r_[np.zeros(n),.00005] if robust else np.zeros(n),jac=True,method='SLSQP',
        bounds=[(0,.4)]*mix+[(-.01,.01)]*5+([(.00005,.05)] if robust else []),
        constraints=[dict(type='ineq',fun=con,jac=jac)],options=dict(maxiter=180,ftol=1e-10))
    name=f'{family}_g{groups}_{objective}';ps={o:np.maximum(base[i]+d[i]@opt.x[:n],0) for i,o in enumerate(b.DEV)}
    folder=ROOT/f'runs/joint_development/{name}';folder.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():np.save(folder/f'{o}.npy',p)
    row=s.report(ps,b.DEV);row.update(name=name,family=family,groups=groups,objective=objective,coefficients=opt.x[:n].tolist(),feature_names=fs[0][2],
        feasible=bool(con(opt.x).min()>=-1e-7),optimizer_success=bool(opt.success),optimizer_message=str(opt.message))
    b.write(folder/'result.json',row);print('JOINT_DEV',name,row['current']['mean_gain_percent'],row['current']['weakest_mean_metric_gain_percent'],row['feasible'],flush=True);return row

def search():
    assert_registration()
    assert b.read(ROOT/'joint_binding.json')['protocol_sha256']==b.sha(ROOT/'joint_protocol.json')
    assert not (ROOT/'runs/joint_frozen.json').exists();rows=[]
    for family in ['pure','fusion','all']:
        for groups in [1,3,5]:
            for objective in ['mean','weakest']:rows.append(fit(family,groups,objective));b.write(ROOT/'runs/joint_screen.json',rows)
    eligible=[r for r in rows if r['feasible'] and r['preferred_five']];selected=[]
    if eligible:
        a=max(eligible,key=lambda r:(round(r['current']['weakest_mean_metric_gain_percent'],5),r['current']['mean_gain_percent']));z=max(eligible,key=lambda r:r['current']['mean_gain_percent'])
        selected=[a]+([z] if a['name']!=z['name'] else [])
    b.write(ROOT/'runs/joint_frozen.json',{'selected':selected,'source_sha256':b.sha(__file__),'protocol_sha256':b.sha(ROOT/'joint_protocol.json'),
        'binding_sha256':b.sha(ROOT/'joint_binding.json'),'created_unix':time.time(),'upstream_confirmation_seen':False})
    print('JOINT_FROZEN',[x['name'] for x in selected],flush=True)

def confirm(manifest):
    assert_registration()
    assert not (ROOT/'runs/joint_confirmation.json').exists();f=b.read(ROOT/'runs/joint_frozen.json');binding=b.read(ROOT/'joint_binding.json')
    assert f['source_sha256']==b.sha(__file__) and f['protocol_sha256']==b.sha(ROOT/'joint_protocol.json') and f['binding_sha256']==b.sha(ROOT/'joint_binding.json')
    new=b.read(manifest)['candidates'];assert [x['name'] for x in new]==[x['name'] for x in binding['candidates']]
    for original,extra in zip(binding['candidates'],new):
        assert original['family']==extra['family'] and original['upstream_frozen_sha256']==extra['upstream_frozen_sha256']
        assert set(extra['predictions'])==set(map(str,b.CONFIRM+[1728]))
        for info in extra['predictions'].values():
            path=(PARENT/info['path']).resolve();assert path.is_relative_to(PARENT.resolve()) and b.sha(path)==info['sha256']
        original['predictions'].update(extra['predictions'])
    b.write(ROOT/'joint_confirmation_binding.json',binding);rows=[];data=b.Data()
    for recipe in f['selected']:
        ps={};name=recipe['name'];folder=ROOT/f'runs/joint_final/{name}';folder.mkdir(parents=True,exist_ok=True)
        for o in b.ALL+[1728]:
            base,d,names,_=design(recipe['family'],recipe['groups'],o,binding);assert names==recipe['feature_names']
            p=np.maximum(base+d@np.array(recipe['coefficients']),0);assert np.isfinite(p).all();ps[o]=p
            if o in b.DEV:np.testing.assert_array_equal(p,np.load(ROOT/f'runs/joint_development/{name}/{o}.npy'))
            np.save(folder/f'{o}.npy',p)
        df=pd.DataFrame(ps[1728],columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:]);df.to_csv(folder/'candidate.csv',index=False)
        row=dict(name=name,all_six=s.report(ps,b.ALL),confirmation_only=s.report(ps,b.CONFIRM),csv_sha256=b.sha(folder/'candidate.csv'))
        rows.append(row);print('JOINT_CONFIRM',name,row['all_six']['current'],flush=True)
    b.write(ROOT/'runs/joint_confirmation.json',dict(results=rows,frozen_sha256=b.sha(ROOT/'runs/joint_frozen.json'),binding_sha256=b.sha(ROOT/'joint_confirmation_binding.json'),historical_not_blind=True,submitted=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','bind','search','confirm']);p.add_argument('--manifest',type=Path);a=p.parse_args()
    globals()[a.command](a.manifest) if a.command in ['bind','confirm'] else globals()[a.command]()
