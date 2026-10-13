"""Pre-registered trajectory regularization against the newly retained five-metric model."""
from pathlib import Path
import argparse,os,sys,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.fft import dct,idct
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent;PARENT=ROOT.parent
sys.path.insert(0,str(PARENT/'fusion_mean_next'))
import mean_run as old
b=old.b
CURRENT='asinh_c288_q35_mean'

def path(origin):return PARENT/f'foundation_scale_next/runs/final/{CURRENT}/{origin}.npy'

def current(origin):
    p=path(origin);reg=b.read(ROOT/'protocol.json');assert b.sha(p)==reg['baseline_hashes'][str(origin)]
    a=np.load(p,allow_pickle=False);assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all();return a

def report(ps,origins):
    rows=[];data=b.Data()
    for o in origins:
        y=data.values[o:o+289];m=b.metrics(y,ps[o]);row={'origin':o,'metrics':m}
        for key,ref in [('current',current(o)),('q15',old.load(o)['current'])]:
            rm=b.metrics(y,ref);r=np.array([m[k]/rm[k] for k in b.METRICS])
            row[key]={'ratios':r.tolist(),'mean_gain_percent':float(100*(1-r.mean()))}
        rows.append(row)
    result={'folds':rows}
    for key in ['current','q15']:
        r=np.array([x[key]['ratios'] for x in rows]);result[key]={'mean_gain_percent':float(100*(1-r.mean())),
            'metric_gain_percent':dict(zip(b.METRICS,(100*(1-r.mean(0))).tolist())),
            'mean_metric_wins':int((r.mean(0)<1).sum()),'improved_origins':int((r.mean(1)<1).sum()),
            'worst_single_deterioration_percent':float(max(0,100*(r.max()-1))),
            'weakest_mean_metric_gain_percent':float(100*(1-r.mean(0).max())),
            'worst_fold_mean_gain_percent':float(100*(1-r.mean(1).max()))}
    c=result['current'];result['eligible']=bool(c['mean_gain_percent']>1e-6 and c['improved_origins']>len(origins)/2 and c['worst_single_deterioration_percent']<=2)
    result['preferred_five']=result['eligible'] and c['mean_metric_wins']==5
    result['fallback_four']=result['eligible'] and c['mean_metric_wins']>=4
    return result

def configs():
    shapes=[{'family':'control','domain':'raw','amount':0,'name':'control'}]
    for family in ['gaussian','median']:
        for domain in ['raw','log']:
            for width in [5,13,37]:shapes.append(dict(family=family,domain=domain,amount=width,name=f'{family}_{domain}_{width}'))
    for k in [8,16,32]:shapes.append(dict(family='dct',domain='log',amount=k,name=f'dct_log_{k}'))
    return [dict(s,objective=o,name=s['name']+'_'+o) for s in shapes for o in ['mean','weakest']]

def register():
    assert not (ROOT/'protocol.json').exists()
    b.write(ROOT/'protocol.json',{'source_sha256':b.sha(__file__),'created_unix':time.time(),'baseline':CURRENT,
        'baseline_hashes':{str(o):b.sha(path(o)) for o in b.ALL+[1728]},'data':b.Data().fingerprint,
        'configs':configs(),'maximum_configs':32,'development':b.DEV,'confirmation':b.CONFIRM,
        'features':'Append 289 frozen forecasts to last72 visible observations. Smooth temporal axis only: Gaussian sigma=(width-1)/6, median window, or retain first K orthonormal DCT modes. Crop forecast segment. No future truth.',
        'gate':'Five predicted-load smooth hats, shape weights [0,.5] and calibration [-.01,.01]. Log delta clipped +/-log(1.5). Control has calibration only.',
        'objectives':['mean five error ratios + .01 mean-squared coefficients','maximize weakest five mean gains + .01 mean-squared coefficients'],
        'constraints':'Every DEV metric mean improves at least .005 percent; each DEV fold metric at most1% worse relative to current and old q15.',
        'selection':'Among feasible majority improving rows, freeze best weakest gain rounded to1e-5 percentage point/tie by mean and best mean if distinct; if empty freeze none and stop. Control can win. No runtime criterion.',
        'historical_not_blind':True,'warning':'DEV/global combination coefficients use DEV labels; only input features are prefix-only. These overlapping historical windows are not an independent chronological blind holdout.',
        'sources':['https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html','https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html','https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dct.html']})
    b.write(ROOT/'environment.json',{'python':sys.version,'numpy':np.__version__,'scipy':__import__('scipy').__version__,'pandas':pd.__version__})

def expert(base,history,cfg):
    assert len(history)>=72
    if cfg['family']=='control':return base.copy()
    joined=np.concatenate([history[-72:],base],axis=0).astype('float64')
    if cfg['domain']=='log':joined=np.log1p(joined)
    if cfg['family']=='gaussian':filtered=gaussian_filter1d(joined,sigma=(cfg['amount']-1)/6,axis=0,mode='nearest')
    elif cfg['family']=='median':filtered=median_filter(joined,size=(cfg['amount'],1),mode='nearest')
    else:
        z=dct(joined,type=2,axis=0,norm='ortho');z[cfg['amount']:]=0;filtered=idct(z,type=2,axis=0,norm='ortho')
    if cfg['domain']=='log':filtered=np.expm1(filtered)
    return np.maximum(filtered[-289:],0)

def design(origin,cfg,values=None):
    values=b.Data().values if values is None else values
    base=current(origin);hats=b.hats(base);pred=expert(base,values[:origin],cfg)
    delta=np.expm1(np.log1p(base)+np.clip(np.log1p(pred)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
    parts=[] if cfg['family']=='control' else [delta[...,None]*hats]
    return base,np.concatenate(parts+[base[...,None]*hats],axis=-1)

def verify():
    values=b.Data().values;rows=[]
    for o in b.ALL+[1728]:
        modified=values.copy();modified[o:]=9e12
        for cfg in configs()[::2]:
            a,d=design(o,cfg,values);aa,dd=design(o,cfg,modified)
            np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(d,dd)
            assert d.shape[:2]==(289,217) and np.isfinite(d).all()
        rows.append({'origin':o,'prefix_exact':True,'step289':'Uses forecasts and past72 observations only'})
    b.write(ROOT/'runs/verification.json',{'checks':rows,'source_sha256':b.sha(__file__)})

def fit(cfg):
    fs=[design(o,cfg) for o in b.DEV];base=np.stack([f[0] for f in fs]);d=np.stack([f[1] for f in fs]);n=d.shape[-1];mix=n-5
    y=np.stack([b.Data().values[o:o+289] for o in b.DEV]);ref=np.array([[b.metrics(y[i],base[i])[m] for m in b.METRICS] for i in range(3)])
    oldref=np.array([[b.metrics(y[i],old.load(o)['current'])[m] for m in b.METRICS] for i,o in enumerate(b.DEV)])
    factor=ref/oldref;scores=b.Scores(y,base,d,ref);robust=cfg['objective']=='weakest'
    def fun(x):
        r,g=scores(x[:n]);penalty=.01*np.mean(x[:n]**2);pg=.02*x[:n]/n
        return (-x[n]+penalty,np.r_[pg,-1.]) if robust else (r.mean()+penalty,g.mean((0,1))+pg)
    def con(x):
        r,g=scores(x[:n]);margin=x[n] if robust else .00005
        return np.r_[1-margin-r.mean(0),(1.01-r).ravel(),(1.01-r*factor).ravel()]
    def jac(x):
        r,g=scores(x[:n]);j=np.concatenate([-g.mean(0),-g.reshape(-1,n),-(g*factor[...,None]).reshape(-1,n)])
        return np.column_stack([j,np.r_[-np.ones(5),np.zeros(j.shape[0]-5)]]) if robust else j
    start=np.r_[np.zeros(n),.00005] if robust else np.zeros(n)
    opt=minimize(fun,start,jac=True,method='SLSQP',bounds=[(0,.5)]*mix+[(-.01,.01)]*5+([(.00005,.05)] if robust else []),
        constraints=[{'type':'ineq','fun':con,'jac':jac}],options={'maxiter':180,'ftol':1e-10})
    ps={o:np.maximum(base[i]+d[i]@opt.x[:n],0) for i,o in enumerate(b.DEV)};folder=ROOT/f"runs/development/{cfg['name']}";folder.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():np.save(folder/f'{o}.npy',p)
    row=report(ps,b.DEV);row.update(name=cfg['name'],config=cfg,coefficients=opt.x[:n].tolist(),feasible=bool(con(opt.x).min()>=-1e-7),optimizer_success=bool(opt.success),optimizer_message=str(opt.message))
    b.write(folder/'result.json',row);print('SHAPE_DEV',row['name'],row['current']['mean_gain_percent'],row['current']['weakest_mean_metric_gain_percent'],row['feasible'],flush=True);return row

def search():
    reg=b.read(ROOT/'protocol.json');assert reg['source_sha256']==b.sha(__file__);assert not (ROOT/'runs/frozen.json').exists()
    rows=[]
    for cfg in reg['configs']:rows.append(fit(cfg));b.write(ROOT/'runs/screen.json',rows)
    eligible=[r for r in rows if r['feasible'] and r['preferred_five']];selected=[]
    if eligible:
        first=max(eligible,key=lambda r:(round(r['current']['weakest_mean_metric_gain_percent'],5),r['current']['mean_gain_percent']));second=max(eligible,key=lambda r:r['current']['mean_gain_percent'])
        selected=[first]+([second] if first['name']!=second['name'] else [])
    b.write(ROOT/'runs/frozen.json',{'selected':selected,'source_sha256':b.sha(__file__),'protocol_sha256':b.sha(ROOT/'protocol.json'),'created_unix':time.time(),'confirmation_seen':False})
    print('SHAPE_FROZEN',[r['name'] for r in selected],flush=True)

def predict(recipe,o):
    base,d=design(o,recipe['config']);return np.maximum(base+d@np.array(recipe['coefficients']),0)

def confirm():
    assert not (ROOT/'runs/confirmation.json').exists();frozen=b.read(ROOT/'runs/frozen.json')
    assert frozen['source_sha256']==b.sha(__file__) and frozen['protocol_sha256']==b.sha(ROOT/'protocol.json')
    results=[];data=b.Data()
    for recipe in frozen['selected']:
        ps={o:predict(recipe,o) for o in b.ALL+[1728]};folder=ROOT/f"runs/final/{recipe['name']}";folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():
            if o in b.DEV:np.testing.assert_array_equal(p,np.load(ROOT/f"runs/development/{recipe['name']}/{o}.npy"))
            np.save(folder/f'{o}.npy',p)
        df=pd.DataFrame(ps[1728],columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:]);df.to_csv(folder/'candidate.csv',index=False)
        row={'name':recipe['name'],'all_six':report(ps,b.ALL),'confirmation_only':report(ps,b.CONFIRM),'csv_sha256':b.sha(folder/'candidate.csv')};results.append(row)
        print('SHAPE_CONFIRM',recipe['name'],row['all_six']['current'],flush=True)
    b.write(ROOT/'runs/confirmation.json',{'results':results,'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'submitted':False,'historical_not_blind':True})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','verify','search','confirm']);a=p.parse_args();globals()[a.command]()
