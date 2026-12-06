"""Independent NumPy reconstruction of registered inputs, outputs, metrics and selection."""
import sys,time,hashlib
sys.dont_write_bytecode=True
import numpy as np
import smoothclock as t
def main():
    t.guard();data=t.c.Data();nativechecks=[];directions={}
    for cfg in t.configs():
        k=cfg['width']
        for o in t.c.DEV:
            path=t.ROOT/'runs/forecasts'/cfg['name']/f'{o}.npy';meta=t.read(path.with_suffix('.json'))
            assert meta['sha256']==t.c.sha(path)
            nativepath=t.P/meta['native_path'];assert meta['native_sha256']==t.c.sha(nativepath)
            assert meta['protocol_sha256']==t.c.sha(t.ROOT/'protocol.json')
            assert meta['source_registration_sha256']==t.c.sha(t.ROOT/'source_registration.json')
            n=(o-11)//32*32
            x=np.ascontiguousarray(np.stack([data.values[j-k+1:j+1].mean(0) for j in range(o-n,o)]).T,dtype=np.float32)
            assert hashlib.sha256(x.tobytes()).hexdigest()==meta['input_sha256']
            native=np.load(nativepath,allow_pickle=False);q=np.load(path,allow_pickle=False)
            assert native.shape==(9,217,289)
            np.testing.assert_array_equal(q,np.maximum(native[4].T.astype(np.float64),0))
            g=t.array(t.G,o);joined=np.concatenate([data.values[o-k+1:o],g])
            m=np.stack([joined[h:h+k].mean(0) for h in range(289)])
            ratio=np.ones_like(m);np.divide(q,m,out=ratio,where=m>0)
            directions[cfg['name'],o]=g*(np.clip(ratio,.5,1.5)-1.)
            nativechecks.append(dict(config=cfg['name'],origin=o,input_shape=list(x.shape),passed=True))
    dev=t.read(t.ROOT/'runs/development.json');assert len(dev['candidates'])==48 and len(dev['controls'])==12
    checks=[];max_pred=0.;max_ratio=0.
    for row in dev['candidates']+dev['controls']:
        ratios={'target':[],'published':[]};coeff=np.array(row['coefficients'])
        for o in t.c.DEV:
            g=t.array(t.G,o);d=g[...,None] if row['control'] else np.stack([directions[row['structure'],o],g],-1)
            p=g/1e6+(d/1e6)@coeff;p*=1e6
            record=row['predictions'][str(o)];path=t.P/record['path'];assert t.c.sha(path)==record['sha256']
            saved=np.load(path,allow_pickle=False)
            error=float(abs(p-saved).max());max_pred=max(max_pred,error)
            np.testing.assert_allclose(p,saved,rtol=1e-14,atol=1e-8)
            metrics=t.c.metrics(data.values[o:o+289],p)
            for ref,base in [('target',t.c.BASE),('published',t.G)]:
                baseline=t.c.metrics(data.values[o:o+289],t.array(base,o))
                ratios[ref].append([metrics[k]/baseline[k] for k in t.c.METRICS])
        eligible=True
        for ref in ratios:
            rr=np.array(ratios[ref]);old=np.array([r['ratios'] for r in row[ref]['folds']])
            max_ratio=max(max_ratio,float(abs(rr-old).max()));np.testing.assert_allclose(rr,old,rtol=0,atol=1e-11)
            wins=int((rr.mean(0)<1-t.TOL).sum());foldwins=int((rr.mean(1)<1-t.TOL).sum())
            ok=bool(wins>=4 and foldwins>len(t.c.DEV)/2 and rr.mean()<1-t.TOL and rr.max()<=1.02+t.TOL)
            assert ok==row[ref]['eligible'];assert wins==row[ref]['metric_wins'];eligible &= ok
        v=np.array(row['optimizer_vector']);physical=np.array(row['coefficients'])
        bounds=[(-.005,.005)] if row['control'] else [(0,1),(-.005,.005)]
        if row['objective']=='balanced':bounds.append((.8,1.02))
        bounded=np.isfinite(v).all() and all(lo-t.TOL<=a<=hi+t.TOL for a,(lo,hi) in zip(v,bounds))
        protected=[i for i in range(5) if i!=row['excluded']]
        rr=np.array(ratios['published']);rt=np.array(ratios['target'])
        cons=np.r_[(1.02-rt).ravel(),(1.02-rr).ravel(),1-rr.mean(0)[protected]]
        if row['objective']=='balanced':cons=np.r_[cons,1-rr.mean(),v[-1]-rr.mean(0)[protected]]
        feasible=bool(bounded and cons.min()>=-t.TOL)
        assert feasible==row['feasible']
        assert abs(float(cons.min())-row['minimum_slack'])<1e-10
        assert bool(eligible and feasible and not row['control'])==row['eligible_for_freeze']
        checks.append(dict(name=row['name'],passed=True,actual_eligible=eligible,feasible=feasible,
            optimizer_success=row['optimizer_success']))
    frozen=t.read(t.ROOT/'runs/frozen.json')
    assert frozen['development_sha256']==t.c.sha(t.ROOT/'runs/development.json')
    assert frozen['protocol_sha256']==t.c.sha(t.ROOT/'protocol.json')
    assert frozen['source_registration_sha256']==t.c.sha(t.ROOT/'source_registration.json')
    assert frozen['verification_sha256']==t.c.sha(t.ROOT/'runs/verification.json')
    chosen=[]
    key=lambda r:(r['published']['metric_wins']!=5,-round(r['target']['mean_gain_percent'],7),sum(v*v for v in r['coefficients']),r['name'])
    for r in sorted([r for r in dev['candidates'] if r['eligible_for_freeze']],key=key):
        duplicate=any(all(np.allclose(np.load(t.P/r['predictions'][str(o)]['path'],allow_pickle=False),
            np.load(t.P/q['predictions'][str(o)]['path'],allow_pickle=False),rtol=1e-10,atol=1e-6) for o in t.c.DEV) for q in chosen)
        if not duplicate:chosen.append(r)
        if len(chosen)==2:break
    assert [r['name'] for r in chosen]==[r['name'] for r in frozen['selected']]
    t.write(t.ROOT/'runs/independent_audit.json',dict(created_unix=time.time(),passed=True,native=nativechecks,
        fits=checks,fit_count=len(checks),maximum_prediction_error=max_pred,maximum_ratio_error=max_ratio,
        selected=[r['name'] for r in chosen],frozen_sha256=t.c.sha(t.ROOT/'runs/frozen.json'),
        source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json'),CONF_read=False,
        independent_reconstruction=True,independent_blind_validation=False))
    print('SMOOTH_AUDIT_PASS',len(checks),[r['name'] for r in chosen],flush=True)
if __name__=='__main__':main()
