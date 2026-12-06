"""Independently reconstruct seasonal innovations and recompute all retained metrics."""
from pathlib import Path
import sys,csv
sys.dont_write_bytecode=True
import numpy as np
import fit as f

def metrics(y,p):
    e=abs(y-p);pct=100*e/y
    return np.array([e.mean(),np.sqrt(np.mean((y-p)**2)),pct.mean(),pct[y>=300000].mean(),pct[y>=1000000].mean()])

def compare(pred,origins,base,saved,data):
    ratios=[]
    for o,row in zip(origins,saved['folds']):
        assert row['origin']==o
        y=data.values[o:o+289];m=metrics(y,pred[o]);r=m/metrics(y,np.load(base/f'{o}.npy',allow_pickle=False))
        assert np.allclose(m,[f.c.metrics(y,pred[o])[k] for k in f.c.METRICS],rtol=1e-12,atol=1e-10)
        assert np.allclose(r,row['ratios'],rtol=0,atol=2e-13);ratios.append(r)
    r=np.array(ratios);mean=r.mean(0);wins=int((mean<1-1e-8).sum());folds=int((r.mean(1)<1-1e-8).sum())
    assert abs(100*(1-r.mean())-saved['mean_gain_percent'])<1e-10
    assert np.allclose(100*(1-mean),list(saved['metric_gain_percent'].values()),rtol=0,atol=1e-10)
    assert wins==saved['metric_wins'] and folds==saved['fold_wins']
    eligible=bool(wins>=4 and mean.mean()<1-1e-8 and folds>len(origins)/2 and r.max()<=1.02+1e-8)
    assert eligible==saved['eligible']
    return r

def native_audit(data):
    checks=[]
    for cfg in f.runtime.configs():
        folder=f.ROOT/'runs/forecasts'/cfg['name']
        for path in sorted(folder.glob('*.npy')):
            o=int(path.stem);meta=f.read(path.with_suffix('.json'));native=f.PROJECT/meta['native_path']
            assert f.c.sha(native)==meta['native_sha256'] and f.c.sha(path)==meta['sha256']
            raw=np.load(native,allow_pickle=False);assert raw.shape==(217,9,289) and np.isfinite(raw).all()
            y=np.array(data.values[:o],dtype=np.float64,order='C');scale=np.maximum(y.mean(0),1.)
            latent=raw[:,4,:].T.astype(np.float64);p=np.zeros((289,217));kind=cfg['transform']
            for h in range(289):
                base=y[o+h-288] if h<288 else p[0]
                if kind=='difference':value=base+latent[h]
                elif kind=='logratio':value=np.expm1(np.log1p(base)+latent[h])
                else:value=base+np.sinh(latent[h])*scale
                p[h]=np.maximum(value,0)
            saved=np.load(path,allow_pickle=False);assert np.allclose(p,saved,rtol=1e-13,atol=1e-7)
            # Rebuild input separately, and prove suffix mutation cannot influence it.
            if kind=='logratio':delta=np.log1p(y[288:])-np.log1p(y[:-288])
            elif kind=='asinh_difference':delta=np.arcsinh((y[288:]-y[:-288])/scale)
            else:delta=y[288:]-y[:-288]
            n=min(len(delta),cfg['context'])//32*32;inp=np.ascontiguousarray(delta[-n:].T,dtype=np.float32)
            assert __import__('hashlib').sha256(inp.tobytes()).hexdigest()==meta['input_sha256']
            checks.append(dict(expert=cfg['name'],origin=o,maximum_reconstruction_error=float(abs(p-saved).max()),native_sha256=meta['native_sha256']))
    for path in sorted((f.ROOT/'runs/forecasts/seasonal_zero').glob('*.npy')):
        o=int(path.stem);p=np.load(path,allow_pickle=False)
        assert np.array_equal(p,np.concatenate([data.values[o-288:o],data.values[o-288:o-287]],0))
    return checks

def rebuild(row,o):
    g=np.load(f.G/f'{o}.npy',allow_pickle=False)
    if row.get('control'):return g+g*row['coefficients'][0]
    alpha,cal=row['coefficients'];name,kind=row['structure'].split('__')
    q=f.expert(name,o)
    if kind=='component_replace':
        b=np.load(f.c.BASE/f'{o}.npy',allow_pickle=False);old=f.median(f.SMALL,o)
        d=.5434514105979565*b/(b+1e6)*(q-old)
    else:d=g/(g+1e6)*(q-g)
    return g+alpha*d+cal*g

def main():
    frozen=f.frozen();data=f.c.Data();dev=f.read(f.ROOT/'runs/development.json');native=native_audit(data);checks=[]
    assert len(dev['candidates'])==84 and len(dev['controls'])==6
    for row in dev['candidates']+dev['controls']:
        pred={};maximum=0.
        for o in f.c.DEV:
            e=row['predictions'][str(o)];path=f.PROJECT/e['path'];assert f.c.sha(path)==e['sha256']
            p=np.load(path,allow_pickle=False);q=rebuild(row,o);assert np.isfinite(p).all() and (p>=0).all()
            assert np.allclose(p,q,rtol=1e-12,atol=1e-7);maximum=max(maximum,float(abs(p-q).max()));pred[o]=p
        target=compare(pred,f.c.DEV,f.c.BASE,row['target'],data);published=compare(pred,f.c.DEV,f.G,row['published'],data)
        protected=[i for i in range(5) if i!=row['excluded']]
        if row['valid']:
            assert target.max()<=1.02+1e-8 and published.max()<=1.02+1e-8 and (published.mean(0)[protected]<=.9999+1e-8).all()
        assert row['eligible_for_freeze']==bool(not row['control'] and row['valid'] and row['target']['eligible'] and row['published']['eligible'])
        checks.append(dict(name=row['name'],maximum_rebuild_error=maximum,eligible=row['eligible_for_freeze']))
    eligible=[r for r in dev['candidates'] if r['eligible_for_freeze']]
    key=lambda r:(-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name'])
    preferred=sorted([r for r in eligible if r['published']['preferred']],key=key);selected=preferred[:1]
    for row in sorted(eligible,key=key):
        if not any(all(np.allclose(np.load(f.PROJECT/row['predictions'][str(o)]['path'],allow_pickle=False),np.load(f.PROJECT/r['predictions'][str(o)]['path'],allow_pickle=False),rtol=1e-10,atol=1e-6) for o in f.c.DEV) for r in selected):selected.append(row)
        if len(selected)==2:break
    assert [r['name'] for r in selected]==[r['name'] for r in frozen['selected']]
    confirmation=[]
    if selected:
        conf=f.read(f.ROOT/'runs/confirmation.json');assert conf['frozen_sha256']==f.c.sha(f.ROOT/'runs/frozen.json')
        for row in conf['candidates']:
            pred={}
            for o in f.c.ALL+[1728]:
                e=row['predictions'][str(o)];path=f.PROJECT/e['path'];assert f.c.sha(path)==e['sha256']
                p=np.load(path,allow_pickle=False);assert np.allclose(p,rebuild(row['recipe'],o),rtol=1e-12,atol=1e-7);pred[o]=p
            for ref,base in [('target',f.c.BASE),('published',f.G)]:
                for group,origins in [('development',f.c.DEV),('confirmation',f.c.CONF),('all',f.c.ALL)]:compare(pred,origins,base,row[ref][group],data)
            path=f.PROJECT/row['official_csv']['path'];assert f.c.sha(path)==row['official_csv']['sha256']
            with path.open(encoding='utf-8',newline='') as fp:lines=list(csv.reader(fp))
            assert lines[0]==['timestamp',*data.columns] and len(lines)==290 and all(len(r)==218 for r in lines)
            assert [r[0] for r in lines[1:]]==data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
            assert np.allclose(np.array([r[1:] for r in lines[1:]],dtype=float),pred[1728],rtol=0,atol=1e-7)
            confirmation.append(dict(name=row['name'],qualified=row['qualifies_upgrade'],csv_sha256=row['official_csv']['sha256']))
    else:assert not (f.ROOT/'runs/confirmation.json').exists()
    result=dict(passed=True,native=native,development=checks,frozen_order=[r['name'] for r in selected],confirmation=confirmation,
        source_registration_sha256=f.c.sha(f.ROOT/'source_registration.json'),protocol_sha256=f.c.sha(f.ROOT/'protocol.json'),
        frozen_sha256=f.c.sha(f.ROOT/'runs/frozen.json'),audit_source_sha256=f.c.sha(__file__),historical_exploratory=True,independent_blind_validation=False)
    f.write(f.ROOT/'runs/independent_audit.json',result);print('INDEPENDENT_AUDIT_PASS',len(checks),'fits',len(native),'native',len(confirmation),'confirmed',flush=True)

if __name__=='__main__':main()
