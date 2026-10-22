"""Independent restoration, metrics, input hashes and frozen-selection audit."""
import json,argparse
import numpy as np
from scipy.optimize import brentq
import composition as r

def independent_direction(origin,method):
    g=r.ev.load(r.G/f'{origin}.npy');q=np.load(r.native_path(method,origin),allow_pickle=False)
    med=q[4].T.astype(np.float64)
    if method=='clr_share':s=np.exp(med-np.max(med,1,keepdims=True))
    elif method=='raw_share':s=np.maximum(med,1e-12)
    else:s=np.maximum(med,0.)+1.
    s/=s.sum(1,keepdims=True);s=np.maximum(s,1e-12);s/=s.sum(1,keepdims=True)
    out=np.empty_like(g)
    for h in range(289):
        a=.5*g[h];b=1.5*g[h];ss=s[h];total=g[h].sum()
        lo=np.min(a/ss);hi=np.max(b/ss)
        root=brentq(lambda k:np.clip(k*ss,a,b).sum()-total,lo,hi,xtol=1e-7,rtol=1e-14)
        out[h]=np.clip(root*ss,a,b)
    return out-g

def main(check_only=False):
    r.guard();dev=r.read(r.ROOT/'runs/development.json');frozen=r.read(r.ROOT/'runs/frozen.json')
    assert dev['total_fits']==24 and len(dev['rows'])==18 and len(dev['controls'])==6
    binding=r.read(r.ROOT/'runs/expert_binding.json')
    for path,h in binding['files'].items():assert r.sha(r.P/path)==h
    sources=r.read(r.ROOT/'source_registration.json');model=r.read(r.ROOT/'runs/model_verification_dev.json')
    assert model['passed'] and model['reload_max_error']==0 and model['native_count']==6
    assert model['source_registration_sha256']==r.sha(r.ROOT/'source_registration.json')
    values=r.ev.Data().values;native_checks=[];directions={};max_direction=0.
    for method in r.METHODS:
        for o in r.DEV:
            path=r.native_path(method,o);meta=r.read(path.with_suffix('.json'))
            assert meta['sha256']==r.sha(path)
            if method in r.MAIN:
                past=np.array(values[o-576:o],dtype=np.float64,order='C')
                if method=='raw_share':x=(past+1)/np.sum(past+1,1,keepdims=True)
                else:x=np.log1p(past)-np.log1p(past).mean(1,keepdims=True)
                x=np.array(x.T,dtype=np.float32,order='C')
                assert r.array_sha(x)==meta['input_sha256']
                assert meta['source_registration_sha256']==r.sha(r.ROOT/'source_registration.json')
                assert meta['protocol_sha256']==r.sha(r.ROOT/'protocol.json')
                assert meta['last_forecast_index']==o+288 and meta['last_history_index']==o-1
                native_checks.append(dict(method=method,origin=o,input_sha256=meta['input_sha256'],native_sha256=meta['sha256']))
            d=independent_direction(o,method);registered=r.design(o,method)[1][...,0]
            max_direction=max(max_direction,float(np.max(np.abs(d-registered))))
            np.testing.assert_allclose(d,registered,rtol=1e-10,atol=1e-6)
            directions[method,o]=d
    max_prediction=max_ratio=0.;rows=[]
    for row in dev['rows']+dev['controls']:
        pred={};x=np.asarray(row['coefficients'])
        assert np.isfinite(x).all() and abs(x[-1])<=.005+1e-12
        if not row['control']:assert 0<=x[0]<=1
        for o in r.DEV:
            g=r.ev.load(r.G/f'{o}.npy')
            p=g+x[-1]*g if row['control'] else g+x[0]*directions[row['method'],o]+x[-1]*g
            rec=row['predictions'][str(o)];path=r.P/rec['path'];assert r.sha(path)==rec['sha256']
            saved=r.ev.load(path);np.testing.assert_allclose(p,saved,rtol=1e-11,atol=1e-6)
            max_prediction=max(max_prediction,float(np.max(abs(p-saved))));pred[o]=p
        c=r.ev.evaluate(pred);t=r.ev.evaluate(pred,reference=r.TARGET)
        for report,stored in [(c,row['current']),(t,row['target'])]:
            diff=float(np.max(abs(np.array(report['ratios'])-stored['ratios'])));max_ratio=max(max_ratio,diff)
            assert diff<1e-11 and report['eligible']==stored['eligible']
        protected=[i for i in range(5) if i!=row['excluded']]
        rr=np.array(c['ratios']);tt=np.array(t['ratios'])
        slack=np.r_[1.02-rr.ravel(),1.02-tt.ravel(),1-rr.mean(0)[protected]].min()
        assert (slack>=-r.TOL)==row['feasible']
        rows.append(dict(name=row['name'],current_gain_percent=c['mean_gain_percent'],metric_wins=c['metric_wins'],eligible=c['eligible']))
    accepted=[]
    for row in dev['rows']:
        cal=next(x for x in dev['controls'] if x['excluded']==row['excluded'])
        raw=next(x for x in dev['rows'] if x['method']=='raw_closure_control' and x['excluded']==row['excluded'])
        eligible=bool(row['method'] in r.MAIN and row['feasible'] and row['current']['eligible'] and row['target']['eligible'] and
            row['current']['mean_gain_percent']>cal['current']['mean_gain_percent']+1e-6 and
            row['current']['mean_gain_percent']>raw['current']['mean_gain_percent']+1e-6)
        assert eligible==row['eligible_for_freeze']
        if eligible:accepted.append(row)
    accepted.sort(key=lambda x:(-(x['current']['metric_wins']==5),-round(x['current']['mean_gain_percent'],7),sum(v*v for v in x['coefficients']),x['name']))
    chosen=[]
    for x in accepted:
        if any(x['method']==z['method'] and np.allclose(x['coefficients'],z['coefficients'],rtol=1e-9,atol=1e-10) for z in chosen):continue
        chosen.append(x)
        if len(chosen)==2:break
    assert [x['name'] for x in chosen]==[x['name'] for x in frozen['selected']]
    r.guard()
    report=dict(passed=True,fit_count=24,prediction_count=72,native_count=6,
        selected=[x['name'] for x in chosen],independent_projection='SciPy brentq instead of registered80-stepbisection',
        max_direction_difference=max_direction,max_prediction_difference=max_prediction,max_ratio_difference=max_ratio,
        native_checks=native_checks,rows=rows,source_registration_sha256=r.sha(r.ROOT/'source_registration.json'),
        development_sha256=r.sha(r.ROOT/'runs/development.json'),frozen_sha256=r.sha(r.ROOT/'runs/frozen.json'),
        CONF_read=False,registered_sources_unchanged=True)
    if check_only:
        stored=r.read(r.ROOT/'runs/independent_audit.json')
        for k in ['passed','fit_count','prediction_count','native_count','selected','source_registration_sha256','development_sha256','frozen_sha256']:
            assert report[k]==stored[k],k
    else:r.write(r.ROOT/'runs/independent_audit.json',report)
    print('INDEPENDENT_AUDIT_PASS',max_direction,max_prediction,max_ratio)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');args=ap.parse_args();main(args.check)
