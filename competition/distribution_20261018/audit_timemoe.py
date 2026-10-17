"""Parent verification without importing the model or its fitting implementation."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;S=P/'foundation_timemoe_20261018'
sys.path.insert(0,str(P/'refinement_20261018'))
from audit_fusion import sha,read,metric

def main():
    p=read(S/'protocol.json');reg=read(S/'source_registration.json');dev=read(S/'runs/development.json');frozen=read(S/'runs/frozen.json')
    assert reg['protocol_sha256']==sha(S/'protocol.json')==frozen['protocol_sha256']
    assert frozen['source_registration_sha256']==sha(S/'source_registration.json')
    assert frozen['development_sha256']==sha(S/'runs/development.json')
    for field in ['source_sha256','development_input_sha256']:
        for path,h in reg[field].items():assert sha(P/path)==h,path
    data=P/'lstm_scratch/data'
    if not (data/'cell_217_train.csv').exists():data=P/'forecast/data'
    assert sha(data/'cell_217_train.csv')==p['data']['train_sha256']
    y=pd.read_csv(data/'cell_217_train.csv').iloc[:,1:].to_numpy(dtype=float)
    ver=read(S/'runs/model_verification.json');assert ver['passed'] and len(ver['checks'])==8
    assert ver['source_registration_sha256']==sha(S/'source_registration.json')
    assert all(all(r[k]==0 for k in ['future_mutation_max_error','step289_max_error','reload_max_error','reload_step289_max_error']) for r in ver['checks'])
    points={};checks=[]
    for cfg in p['configs']:
        for o in [720,864,1008]:
            path=S/'runs/forecasts'/cfg['name']/f'{o}.npy';m=read(path.with_suffix('.json'))
            assert m['sha256']==sha(path) and m['protocol_sha256']==sha(S/'protocol.json')
            assert m['source_registration_sha256']==sha(S/'source_registration.json')
            raw=np.load(P/m['native_path'],allow_pickle=False);assert sha(P/m['native_path'])==m['native_sha256']
            x=np.array(y[o-cfg['context']:o].T,dtype=float,copy=True,order='C')
            if cfg['transform']=='log1p':x=np.log1p(x)
            mean=x.mean(-1,keepdims=True);scale=np.maximum(x.std(-1,keepdims=True,ddof=1),1e-8)
            for a,key in [(((x-mean)/scale).astype(np.float32),'normalized_input_sha256'),(mean,'mean_sha256'),(scale,'scale_sha256')]:
                assert hashlib.sha256(a.tobytes()).hexdigest()==m[key]
            point=raw.astype(float)*scale+mean
            if cfg['transform']=='log1p':point=np.expm1(point)
            point=np.maximum(point,0).T;saved=np.load(path,allow_pickle=False)
            assert saved.shape==(289,217) and np.allclose(point,saved,rtol=1e-14,atol=0)
            assert all(n==cfg['context']+289 for _,n in m['full_output_shapes'])
            assert sum(b for b,_ in m['full_output_shapes'])==217 and m['prefix_output_exact'] and m['input_unchanged']
            points[cfg['name'],o]=saved;checks.append(dict(name=cfg['name'],origin=o,max_restore_delta=float(abs(point-saved).max())))
    refs={'target':P/'accuracy_seed_next/runs/objective_blend/equal_average','published':P/'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'}
    reviewed=[]
    for row in dev['candidates']+dev['controls']:
        coef=row['coefficients'];ratios={key:[] for key in refs}
        for o in [720,864,1008]:
            g=np.load(refs['published']/f'{o}.npy');expected=g*(1+coef[-1])
            if not row['control']:expected+=coef[0]*g/(g+1e6)*(points[row['structure'],o]-g)
            info=row['predictions'][str(o)];assert sha(P/info['path'])==info['sha256']
            actual=np.load(P/info['path']);assert np.allclose(expected,actual,rtol=1e-13,atol=1e-8)
            for key,ref in refs.items():ratios[key].append(metric(y[o:o+289],actual)/metric(y[o:o+289],np.load(ref/f'{o}.npy')))
        eligible=[]
        for key,rs in ratios.items():
            rr=np.array(rs);saved=row[key]
            assert np.allclose(rr,[r['ratios'] for r in saved['folds']],rtol=1e-12,atol=0)
            wins=int((rr.mean(0)<1-1e-8).sum());folds=int((rr.mean(1)<1-1e-8).sum())
            ok=bool(wins>=4 and folds>=2 and rr.mean()<1-1e-8 and rr.max()<=1.02+1e-8)
            assert ok==saved['eligible'];eligible.append(ok)
        protected=[i for i in range(5) if i!=row['excluded']]
        slack=min((1.02-np.array(ratios['target'])).min(),(1.02-np.array(ratios['published'])).min(),(1-np.array(ratios['published']).mean(0)[protected]).min())
        assert row['valid']==bool(row['optimizer_success'] and slack>=-1e-8)
        assert row['eligible_for_freeze']==bool(not row['control'] and row['valid'] and all(eligible))
        reviewed.append(dict(name=row['name'],coefficients=coef,eligible=row['eligible_for_freeze']))
    assert len(reviewed)==54 and not any(r['eligible'] for r in reviewed)
    assert not frozen['selected'] and not (S/'runs/confirmation.json').exists()
    result=dict(passed=True,source_sha256=sha(Path(__file__)),point_restoration=checks,development=reviewed,selected=[],CONF_read=False)
    (ROOT/'timemoe_independent_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('PARENT_TIMEMOE_AUDIT_PASS',len(checks),len(reviewed))

if __name__=='__main__':main()
