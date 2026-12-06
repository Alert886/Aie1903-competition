"""Finite prefix-only distribution-shape experiment; historical exploration, not calibration proof."""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

R = Path(__file__).resolve().parent
P = R.parent
DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
ALL = sorted(DEV + CONF)
KEYS = ['MAE', 'RMSE', 'MAPE', 'M3', 'M6']
G = P / 'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'
B = P / 'accuracy_seed_next/runs/objective_blend/equal_average'
TRAIN = P / 'lstm_scratch/data/cell_217_train.csv'
CONFIGS = [dict(name=f'{mode}_h{n}', mode=mode, history=n)
           for mode in ['ecdf_absolute', 'ecdf_anchored', 'iqr_anchored'] for n in [288, 576]]
TOL = 1e-8

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def write(p, value):
    assert not p.exists(), str(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def values():
    a = pd.read_csv(TRAIN).iloc[:, 1:].to_numpy(dtype=np.float64)
    assert a.shape == (1728, 217) and np.isfinite(a).all() and (a > 0).all()
    return a

def load_ref(folder, origin):
    a = np.load(folder/f'{origin}.npy', allow_pickle=False).astype(np.float64)
    assert a.shape == (289, 217) and np.isfinite(a).all() and (a >= 0).all()
    return a

def shape_delta(history, forecast, mode):
    """Time ordering is inherited from the forecast; no target labels enter this function."""
    assert history.ndim == forecast.ndim == 2 and history.shape[1] == forecast.shape[1]
    assert len(forecast) >= 2 and len(history) >= 2
    assert np.isfinite(history).all() and np.isfinite(forecast).all()
    assert (history >= 0).all() and (forecast >= 0).all()
    h, g = history.astype(np.float64), forecast.astype(np.float64)
    constant = np.ptp(g, axis=0) <= 1e-12 * np.maximum(g.max(axis=0), 1)
    med = np.median(g, axis=0)
    if mode.startswith('ecdf'):
        # Midranks preserve ties. A full empirical inverse avoids arbitrary quantile grids.
        probability = (rankdata(g, method='average', axis=0)-1)/(len(g)-1)
        ordered = np.sort(h, axis=0)
        index = probability*(len(h)-1)
        low = np.floor(index).astype(int)
        high = np.minimum(low+1, len(h)-1)
        cols = np.arange(g.shape[1])[None, :]
        q = ordered[low, cols]*(1-(index-low)) + ordered[high, cols]*(index-low)
        if mode == 'ecdf_anchored':
            q *= med/np.maximum(np.median(q, axis=0), 1e-30)
    elif mode == 'iqr_anchored':
        hg = np.quantile(h, [.25, .75], axis=0)
        gg = np.quantile(g, [.25, .75], axis=0)
        multiplier = (hg[1]-hg[0])/np.maximum(gg[1]-gg[0], 1e-30)
        q = np.maximum(med+(g-med)*multiplier, 0)
    else:
        raise ValueError(mode)
    ratio = np.clip(q/np.maximum(g, 1e-30), .5, 1.5)
    delta = g*(ratio-1)
    delta[:, constant] = 0
    assert np.isfinite(delta).all()
    return delta

def delta_for(a, o, g, config):
    assert o >= config['history']
    return shape_delta(a[o-config['history']:o].copy(), g, config['mode'])

def metrics(y, p):
    e = np.abs(p-y)
    return np.array([e.mean(), np.sqrt(np.mean(e**2)), 100*np.mean(e/y),
                     100*np.mean((e/y)[y >= 300000]), 100*np.mean((e/y)[y >= 1000000])])

def score(y, p, ref):
    ratios = np.stack([metrics(a,b)/metrics(a,c) for a,b,c in zip(y,p,ref)])
    means = ratios.mean(0)
    eligible = bool(ratios.mean() < 1-TOL and (means < 1-TOL).sum() >= 4
                    and (ratios.mean(1) < 1-TOL).sum() > len(y)/2 and ratios.max() <= 1.02+TOL)
    return dict(mean_gain_percent=float(100*(1-ratios.mean())),
                metric_gain_percent=dict(zip(KEYS,(100*(1-means)).tolist())),
                metric_wins=int((means < 1-TOL).sum()),
                fold_wins=int((ratios.mean(1) < 1-TOL).sum()),
                worst_single_deterioration_percent=float(max(0,100*(ratios.max()-1))),
                ratios=ratios.tolist(), eligible=eligible)

def loss_jac(y, g, d, x):
    p = (1+x[1])*g+x[0]*d
    residual = p-y
    sign = np.sign(residual)
    rmse = np.sqrt(np.mean(residual**2))
    grad_p = [sign/sign.size, residual/(max(rmse,1e-30)*sign.size),
              100*sign/y/sign.size]
    for threshold in [300000, 1000000]:
        mask = y >= threshold
        grad_p.append(100*sign/y*mask/mask.sum())
    jac = np.array([[np.sum(v*d),np.sum(v*g)] for v in grad_p])
    return metrics(y,p), jac

def cpu_checks():
    rng = np.random.default_rng(42)
    h = np.exp(rng.normal(5,.3,(289,5)))
    identity = shape_delta(h,h,'ecdf_absolute')
    assert np.max(np.abs(identity)) < 1e-10
    tied = np.round(h/10)*10
    for mode in ['ecdf_absolute','ecdf_anchored','iqr_anchored']:
        assert np.all(shape_delta(h,np.ones_like(h)*100,mode) == 0)
        dd = shape_delta(h,tied,mode)
        for c in range(5):
            for value in np.unique(tied[:,c]):
                assert np.ptp(dd[tied[:,c]==value,c]) < 1e-12
        assert np.all(shape_delta(np.zeros_like(h),np.zeros_like(h),mode) == 0)
    a = values()
    cases = []
    for o in DEV:
        g = load_ref(G,o)
        altered = a.copy(); altered[o:] = rng.lognormal(10,3,altered[o:].shape)
        for cfg in CONFIGS:
            dd = delta_for(a,o,g,cfg)
            assert np.array_equal(dd,delta_for(altered,o,g,cfg))
            assert np.array_equal(delta_for(a[:o],o,g,cfg),dd)
            y = a[o:o+289]; x=np.array([.123,.00123]); _,jac=loss_jac(y,g,dd,x)
            numeric=np.column_stack([(loss_jac(y,g,dd,x+np.eye(2)[i]*1e-6)[0]-
                                      loss_jac(y,g,dd,x-np.eye(2)[i]*1e-6)[0])/2e-6 for i in range(2)])
            relative=float(np.max(np.abs(jac-numeric)/np.maximum(np.abs(jac),1)))
            assert relative < 1e-5, relative
            cases.append(dict(origin=o,config=cfg['name'],future_mutation_max_abs=0,
                              truncated_prefix_max_abs=0,jacobian_relative_max=relative))
    write(R/'cpu_checks.json',dict(cases=cases,synthetic_identity_max_abs=float(abs(identity).max()),
        ties_constant_zero_tests=True,CONF_labels_read=False))

def register():
    files=[Path(__file__),TRAIN,*[folder/f'{o}.npy' for folder in [G,B] for o in DEV]]
    write(R/'protocol.json',dict(created_unix=time.time(),development=DEV,confirmation=CONF,
        configs=CONFIGS,source_sha256={p.relative_to(P).as_posix():sha(p) for p in files},
        rationale='Test prefix empirical distribution shape as a small monotone adjustment. This is a heuristic shape prior, not calibrated conditional quantiles. Observed variability includes unpredictable noise, so matching it can worsen point losses.',
        dedup='Prior load, clock, variance gates, smoothing and residual correction tested; empirical rank-preserving distribution mapping not previously tested.',
        mapping='Per-cell last288/576 visible observations. Map ranks of all289 known forecast values to empirical history quantiles by linear interpolation. Absolute and median-anchored variants, plus IQR-anchored linear shape controls. Equal forecast values share midrank. Constant forecast column is unchanged. Correction clipped to half forecast magnitude. No future labels.',
        equation='p=(1+cal)*g+alpha*d; alpha in[0,1], cal in[-.005,.005]; penalty .001*alpha^2+.01*cal^2',
        fit_count=42,fit='6 experts times(all5 protected or eachoneexcluded) plus6 calonly controls; one SLSQP start[0,0],maxiter300,ftol1e-12. Mean protected ratio<=1,allindividualratios<=1.02 for both references. Actual eligibility separate from solver success. Finite feasible unsuccessful result may be selected but is not an optimum certificate.',
        selection='Require>=4 strictmeanwins,overallmeanlower,majorityfoldslower,allfoldmetricratios<=1.02+1e-8 against BOTH stable and fixedtarget. Prefer5wins,thenmean gain,thenworst ratio. Freeze top2 distinct mapping modes,at most1 per mode. NoCONF before umbrella global freeze. Do not retune on CONF.',
        controls='calonly;matchedIQRanchored samehistoricalwindow;allinclude identicalglobalcal. IQR canbe selected but mustbe labelledlinearcontrol.',
        limitations='All windows historically exposed/overlap. Distribution-mapping papers concern different tasks and metrics; their guarantees do not transfer.',
        sources=[dict(url='https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2019GL086689',use='Empirical quantile mapping mechanism; climate/reconstruction setting, not cellular forecast validation'),
                 dict(url='https://arxiv.org/abs/2108.03210',use='Point forecast calibration is functional dependent; matching marginals does not prove calibration')]))
    print('REGISTERED',sha(R/'protocol.json'))

def verify():
    for name,h in read(R/'protocol.json')['source_sha256'].items():
        assert sha(P/name)==h, name

def develop():
    verify(); assert read(R/'cpu_checks.json')['CONF_labels_read'] is False
    a=values(); yy=[a[o:o+289] for o in DEV]; gg=[load_ref(G,o) for o in DEV]; bb=[load_ref(B,o) for o in DEV]
    base_g=np.stack([metrics(y,g) for y,g in zip(yy,gg)])
    base_b=np.stack([metrics(y,b) for y,b in zip(yy,bb)])
    rows=[]
    for cfg in CONFIGS+[dict(name='calonly',mode='calonly',history=0)]:
        dd=[delta_for(a,o,g,cfg) if cfg['mode']!='calonly' else np.zeros_like(g) for o,g in zip(DEV,gg)]
        for excluded in [None]+list(range(5)):
            protected=[i for i in range(5) if i!=excluded]
            def parts(x):
                results=[loss_jac(y,g,d,x) for y,g,d in zip(yy,gg,dd)]
                return np.stack([r[0] for r in results]),np.stack([r[1] for r in results])
            def fun(x):
                m,j=parts(x)
                return float((m/base_g).mean()+.001*x[0]**2+.01*x[1]**2)
            def jac(x):
                m,j=parts(x)
                return (j/base_g[:,:,None]).mean((0,1))+[.002*x[0],.02*x[1]]
            def constraints(x):
                m,_=parts(x)
                return np.concatenate(
                    [(1.02-m/base_g).ravel(),(1.02-m/base_b).ravel(),
                     1-(m/base_g).mean(0)[protected],1-(m/base_b).mean(0)[protected]])
            def constraints_jac(x):
                _,j=parts(x)
                return np.concatenate([(-j/base_g[:,:,None]).reshape(-1,2),(-j/base_b[:,:,None]).reshape(-1,2),
                    (-j/base_g[:,:,None]).mean(0)[protected],(-j/base_b[:,:,None]).mean(0)[protected]])
            opt=minimize(fun,[0.,0.],jac=jac,method='SLSQP',bounds=[(0,0 if cfg['mode']=='calonly' else 1),(-.005,.005)],
                constraints=[dict(type='ineq',fun=constraints,jac=constraints_jac)],options=dict(maxiter=300,ftol=1e-12))
            x=opt.x; pp=[(1+x[1])*g+x[0]*d for g,d in zip(gg,dd)]
            stable=score(yy,pp,gg); target=score(yy,pp,bb)
            feasible=bool(np.isfinite(x).all() and constraints(x).min()>=-TOL and
                          -TOL<=x[0]<=1+TOL and -.005-TOL<=x[1]<=.005+TOL)
            name=cfg['name']+'_exclude_'+('none' if excluded is None else KEYS[excluded])
            rows.append(dict(name=name,config=cfg,excluded=excluded,coefficients=x.tolist(),solver_success=bool(opt.success),
                solver_message=str(opt.message),iterations=int(opt.nit),min_constraint=float(constraints(x).min()),feasible=feasible,
                versus_stable=stable,versus_target=target,eligible=bool(feasible and stable['eligible'] and target['eligible'])))
            print(name,round(stable['mean_gain_percent'],6),stable['metric_wins'],bool(rows[-1]['eligible']),flush=True)
    rank=sorted([r for r in rows if r['eligible']],key=lambda r:(-r['versus_stable']['metric_wins'],
         -r['versus_stable']['mean_gain_percent'],r['versus_stable']['worst_single_deterioration_percent']))
    chosen=[];modes=set()
    for row in rank:
        if row['config']['mode'] not in modes:
            chosen.append(row);modes.add(row['config']['mode'])
        if len(chosen)==2:break
    write(R/'development.json',dict(protocol_sha256=sha(R/'protocol.json'),rows=rows,CONF_read=False))
    write(R/'frozen.json',dict(protocol_sha256=sha(R/'protocol.json'),development_sha256=sha(R/'development.json'),
         selected=chosen,CONF_read=False,awaiting_umbrella_freeze=True))
    print('FROZEN',len(chosen),sha(R/'frozen.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','cpu_checks','develop']);args=p.parse_args()
    globals()[args.mode]()
