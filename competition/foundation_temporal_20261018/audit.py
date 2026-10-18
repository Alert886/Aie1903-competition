"""Read-only independent DEV arithmetic audit; never fits or reads CONF forecasts."""
from pathlib import Path
import sys,json,hashlib
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent;P=R.parent
DEV=[720,864,1008];KEYS=['MAE','RMSE','MAPE','M3','M6'];TOL=1e-8
G=P/'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'
B=P/'accuracy_seed_next/runs/objective_blend/equal_average'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def arr(p):return np.load(p,allow_pickle=False)
def metric(y,p):
    error=np.abs(y-p);relative=100*error/y
    return np.array([error.mean(),np.sqrt(np.mean(error**2)),relative.mean(),
        relative[y>=300000].mean(),relative[y>=1000000].mean()])
def qualified(r):
    return bool((r.mean(0)<1-TOL).sum()>=4 and r.mean()<1-TOL and
                (r.mean(1)<1-TOL).sum()>len(r)/2 and r.max()<=1.02+TOL)

def main():
    protocol=read(R/'protocol.json');reg=read(R/'source_registration.json')
    assert reg['protocol_sha256']==sha(R/'protocol.json')
    for field in ['source_sha256','development_input_sha256']:
        for name,digest in reg[field].items():assert sha(P/name)==digest,name
    values=pd.read_csv(P/'lstm_scratch/data/cell_217_train.csv').iloc[:,1:].to_numpy(dtype=np.float64)
    assert values.shape==(1728,217) and (values>0).all()
    native_checks=[];point={};block={}
    for cfg in protocol['configs']:
        name=cfg['name'];k=cfg['block'];block[name]=k
        for o in DEV:
            m=read(R/'runs/forecasts'/name/f'{o}.json')
            nativepath=P/m['native_path'];pointpath=R/'runs/forecasts'/name/f'{o}.npy'
            assert m['protocol_sha256']==sha(R/'protocol.json')
            assert m['source_registration_sha256']==sha(R/'source_registration.json')
            assert m['native_sha256']==sha(nativepath) and m['sha256']==sha(pointpath)
            raw=arr(nativepath);assert raw.shape==(9,217,288//k)
            n=o//k//32*32;past=values[:o]
            coarse=np.stack([past[a:a+k].mean(0) for a in range(o-n*k,o,k)])
            scale=np.maximum(past.mean(0),1.)
            x=coarse if cfg['transform']=='raw' else np.arcsinh(coarse/scale)
            x=np.ascontiguousarray(x.T,dtype=np.float32)
            assert hashlib.sha256(x.tobytes()).hexdigest()==m['input_sha256']
            assert hashlib.sha256(scale.tobytes()).hexdigest()==m['scale_sha256']
            assert m['first_visible_index']==o-n*k and m['last_visible_index']==o-1
            q=raw[4].T.astype(np.float64)
            if cfg['transform']=='asinh':q=np.sinh(q)*scale
            q=np.maximum(q,0)
            saved=arr(pointpath)
            if cfg['transform']=='raw':np.testing.assert_array_equal(q,saved)
            else:np.testing.assert_allclose(q,saved,rtol=1e-14,atol=0)
            native_checks.append(dict(name=name,origin=o,input_sha_verified=True,
                point_max_abs=float(np.max(abs(q-saved))),point_max_relative=float(np.max(abs(q-saved)/np.maximum(abs(saved),1e-30)))))
            point[name,o]=saved
    block['raw5_control']=1
    for o in DEV:point['raw5_control',o]=arr(P/'foundation_toto_20261018/runs_v2/forecasts/raw_joint_c576'/f'{o}.npy')[:,4,:288].T.astype(np.float64)
    results=read(R/'runs/development.json');rows=results['candidates']+results['controls']
    assert len(results['candidates'])==48 and len(results['controls'])==6
    checks=[];eligible=[]
    for row in rows:
        predictions={};ratios={key:[] for key in ['target','published']}
        x=np.array(row['coefficients'],dtype=np.float64)
        assert np.isfinite(x).all() and -.005-TOL<=x[-1]<=.005+TOL
        for o in DEV:
            g=arr(G/f'{o}.npy').astype(np.float64)
            if row['control']:p=g+x[0]*g
            else:
                assert -TOL<=x[0]<=1+TOL
                k=block[row['structure']];q=point[row['structure'],o]
                fine=g[:288].reshape(-1,k,217);mean=fine.mean(1)
                factor=np.ones_like(mean);np.divide(q,mean,out=factor,where=mean>0)
                factor=np.clip(factor,.5,1.5)
                d=np.zeros_like(g);d[:288]=(fine*(factor[:,None]-1)).reshape(288,217)
                assert np.array_equal(d[288],np.zeros(217))
                p=g+x[0]*d+x[1]*g
            entry=row['predictions'][str(o)];path=P/entry['path'];assert sha(path)==entry['sha256']
            saved=arr(path);np.testing.assert_allclose(p,saved,rtol=1e-14,atol=1e-8)
            assert saved.shape==(289,217) and np.isfinite(saved).all() and (saved>=0).all()
            predictions[o]=saved
            for key,folder in [('target',B),('published',G)]:
                ratios[key].append(metric(values[o:o+289],saved)/metric(values[o:o+289],arr(folder/f'{o}.npy')))
        ratios={key:np.array(v) for key,v in ratios.items()}
        for key,r in ratios.items():
            np.testing.assert_allclose(r,[v['ratios'] for v in row[key]['folds']],rtol=0,atol=1e-11)
            assert qualified(r)==row[key]['eligible']
        protected=[i for i in range(5) if i!=row['excluded']]
        slack=np.r_[(1.02-ratios['target']).ravel(),(1.02-ratios['published']).ravel(),1-ratios['published'].mean(0)[protected]].min()
        feasible=bool(slack>=-TOL)
        assert abs(slack-row['minimum_slack'])<1e-11 and feasible==row['feasible']
        ok=not row['control'] and feasible and all(qualified(r) for r in ratios.values())
        assert ok==row['eligible_for_freeze']
        if ok:eligible.append(row)
        checks.append(dict(name=row['name'],eligible=ok,feasible=feasible,optimizer_success=row['optimizer_success']))
    f=read(R/'runs/frozen.json')
    for field,filename in [('protocol_sha256','protocol.json'),('source_registration_sha256','source_registration.json'),
                           ('development_sha256','runs/development.json'),('verification_sha256','runs/verification.json')]:
        assert f[field]==sha(R/filename)
    key=lambda r:(r['published']['metric_wins']!=5,-round(r['target']['mean_gain_percent'],7),sum(v*v for v in r['coefficients']),r['name'])
    selected=[]
    for row in sorted(eligible,key=key):
        if any(all(np.allclose(arr(P/row['predictions'][str(o)]['path']),arr(P/q['predictions'][str(o)]['path']),rtol=1e-10,atol=1e-6) for o in DEV) for q in selected):continue
        selected.append(row)
        if len(selected)==2:break
    assert [r['name'] for r in selected]==[r['name'] for r in f['selected']]
    output=R/'runs/independent_development_audit.json';assert not output.exists()
    output.write_text(json.dumps(dict(passed=True,source_sha256=sha(__file__),frozen_sha256=sha(R/'runs/frozen.json'),
        native_cases=len(native_checks),native_checks=native_checks,fit_cases=len(checks),fit_checks=checks,
        selected=[r['name'] for r in selected],CONF_read=False,source_inputs_verified=True,
        asinh_cross_platform_tolerance=dict(rtol=1e-14,atol=0),CUDA_repeat_requirement='exact0 unchanged'),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('INDEPENDENT_DEV_AUDIT_PASS',len(native_checks),len(checks),len(selected),flush=True)

if __name__=='__main__':main()
