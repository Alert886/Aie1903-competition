"""Fixed point decisions from existing Sundial draws; no future labels in decode."""
from pathlib import Path
import os, sys, json, time, argparse, hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.dont_write_bytecode = True
import numpy as np
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / 'branch_transfer_20261018'))
import branch as shared
c = shared.c
SOURCE = PROJECT / 'foundation_sundial_20261018'
CONFIGS = ['raw_c288', 'raw_c576', 'log1p_c288', 'log1p_c576']
SEEDS = [42, 1903, 2026]
read = shared.read
write = shared.write

def samples_path(config, origin, seed):
    return SOURCE / 'runs/samples' / config / str(origin) / f'seed{seed}.npy'

def normalizers(prefix):
    """Online seasonal-lag errors entirely within the available prefix."""
    assert prefix.ndim == 2 and len(prefix) >= 576
    prefix = np.ascontiguousarray(prefix, dtype=np.float64)
    m = c.metrics(prefix[288:], prefix[:-288])
    assert all(m[k] is not None and m[k] > 0 for k in c.METRICS)
    return {k: m[k] / (1e6 if k in ['MAE', 'RMSE'] else 1) for k in c.METRICS}

def risk_decisions(draws, norm):
    """draws[N,S] in positive million-flow units, sorted within each case.

    Five-risk is a surrogate: sqrt(E MSE), and ratio of expected event sums.
    It is not the official score nor E of the random RMSE/threshold ratio.
    """
    y = np.sort(np.asarray(draws, dtype=np.float64), axis=1)
    assert y.ndim == 2 and np.isfinite(y).all() and (y > 0).all()
    n, s = y.shape
    ii = np.arange(n)
    mu = y.mean(1)
    variance = np.mean((y - mu[:, None]) ** 2, 1)
    inverse = 1 / y
    cm = np.cumsum(inverse, axis=1)
    mape = y[ii, np.argmax(cm >= cm[:, -1:] / 2, axis=1)]
    pi3 = float(np.mean(y >= .3))
    pi6 = float(np.mean(y >= 1))
    w = (1 / norm['MAE'] + 100 * inverse / norm['MAPE']) / s
    w += 100 * (y >= .3) * inverse / (s * max(pi3, 1e-8) * norm['M3'])
    w += 100 * (y >= 1) * inverse / (s * max(pi6, 1e-8) * norm['M6'])
    cw = np.cumsum(w, axis=1)
    total = cw[:, -1]
    before = cw - w
    def risk(a):
        return float(np.mean(np.sum(w * abs(a[:, None] - y), 1)) +
                     np.sqrt(np.mean((a - mu)**2 + variance)) / norm['RMSE'])
    a = np.median(y, axis=1)
    trace = [risk(a)]
    converged = False
    for iteration in range(50):
        coefficient = 1 / (norm['RMSE'] * max(np.sqrt(np.mean((a - mu)**2 + variance)), 1e-20))
        after = 2*cw - total[:, None] + coefficient*(y - mu[:, None])
        assert (after[:, -1] >= -1e-10).all()
        index = np.argmax(after >= 0, axis=1)
        upper = y[ii, index]
        lower = y[ii, np.maximum(index-1, 0)]
        root = mu + (total - 2*before[ii, index]) / coefficient
        proposed = np.clip(root, lower, upper)
        value = risk(proposed)
        assert value <= trace[-1] + 1e-10*max(1., trace[-1])
        trace.append(value)
        difference = float(np.max(abs(proposed-a) / np.maximum(abs(a), 1e-6)))
        a = proposed
        if difference < 1e-8:
            converged = True
            break
    assert converged, 'Predeclared 50 iterations did not converge; do not score'
    return {'mape': mape, 'five_risk': a}, dict(risk_trace=trace, iterations=iteration+1,
        converged=converged, predicted_M3_probability=pi3, predicted_M6_probability=pi6,
        future_labels_used=False, risk_is_internal_surrogate=True)

def source_paths():
    return [ROOT/'decision.py', ROOT/'fit.py', ROOT/'checks.py',
        PROJECT/'branch_transfer_20261018/branch.py', PROJECT/'innovation_20261018/common.py',
        PROJECT/'lstm_scratch/lstm_lab/core.py', SOURCE/'protocol.json',
        SOURCE/'source_registration.json', SOURCE/'runs/model_verification.json',
        SOURCE/'runs/independent_audit.json', SOURCE/'run_sundial.py',
        PROJECT/'fusion_innovation_20261018/distribution_run.py']

def register():
    assert not (ROOT/'protocol.json').exists()
    inputs = [samples_path(config,o,seed) for config in CONFIGS for o in c.DEV for seed in SEEDS]
    inputs += [p.with_suffix('.json') for p in inputs]
    inputs += [base/f'{o}.npy' for base in [shared.G,c.BASE] for o in c.DEV]
    p = dict(created_unix=time.time(), data=c.Data().fingerprint, configs=CONFIGS, decisions=['mape','five_risk'],
        development=c.DEV, confirmation=c.CONF, final=1728, seeds=SEEDS, pooled_samples=384,
        source_sha256={x.relative_to(PROJECT).as_posix():c.sha(x) for x in source_paths()},
        input_sha256={x.relative_to(PROJECT).as_posix():c.sha(x) for x in inputs},
        novelty='Apply the previously explored risk-decoding principle to Sundial empirical samples; not a new algorithm. Earlier conditional forest used estimated residual bins, earlier Toto decision fit three quantiles. No new model training.',
        transform='All 3 seeds pooled in original flow after per-draw raw/max or float64 expm1. For this positive-support risk only, floor draws at 1 flow unit before EVERY decision. This fixed numerical convention is not the official treatment of zero targets; observed targets must be >0. No upper clipping.',
        normalizers='Five seasonal-lag-288 errors on prefix[288:] versus prefix[:-288], then MAE/RMSE divided by1e6. Includes only observed prefix labels. No target-window/reference error normalization in decoder.',
        mape='Per output inverse-support-weighted lower median. Minimizes empirical absolute percentage loss on positive floored sample support.',
        five_risk='Sum four expected normalized absolute risks plus sqrt(global expected squared error)/prefix seasonal RMSE. Threshold frequency from sample support only, floor probability1e-8. Majorize RMSE and solve sorted weighted-absolute+quadratic subproblem; <=50 iterations, relative step tolerance1e-8. Failure to converge aborts before scoring.',
        prediction='g=published; p=g+w*g/(g+1e6)*(expert-g)+cal*g. w[0,.6],cal[-.005,.005]. Penalty .001*w^2+.01*cal^2. Matched calibration controls .01*cal^2.',
        fits=48, controls=6, optimizer='SLSQP maxiter300 ftol1e-11 zero start analytic gradients. Minimize mean DEV ratios vs fixed target plus penalty.',
        constraints='All foldmetric ratios vs both references<=1.02. Protect all5 or each4 subset mean vs published<=1. Ratio tolerance1e-8.',
        selection='Both references require >=4 actual mean improvements, majority folds improve, average error lower, worst foldmetric<=2%+tolerance. Prefer5. Freeze<=2 distinct:best5 thenbestmean; rank target gain rounded7 decimals, coefficientnorm,name. Empty freeze stops without CONF.',
        confirmation_procedure='Only frozen selected config samples may be generated on CONF/final using immutable original Sundial runtime. Keep coefficients/decisions frozen; evaluate once. Never change old archives.',
        disclosure='Repeatedly exposed overlapping historical windows; post-confirmation exploratory work, not blind validation. No competition submission.',
        literature=['https://arxiv.org/abs/0912.0902','https://github.com/thuml/Sundial','https://arxiv.org/abs/2502.00816'],
        no_new_GPU_for_development=True)
    write(ROOT/'protocol.json',p)
    write(ROOT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__))
    print('REGISTERED',c.sha(ROOT/'protocol.json'),flush=True)

def guard(check_inputs=True):
    p = read(ROOT/'protocol.json')
    assert p['data'] == c.Data().fingerprint
    for field in ['source_sha256'] + (['input_sha256'] if check_inputs else []):
        for path,h in p[field].items():
            assert c.sha(PROJECT/path)==h,path
    return p, {'protocol_sha256':c.sha(ROOT/'protocol.json')}

def load_draws(config, origin):
    arrays=[]
    for seed in SEEDS:
        path=samples_path(config,origin,seed)
        meta=read(path.with_suffix('.json'))
        assert meta['sha256']==c.sha(path)
        assert meta['protocol_sha256']==c.sha(SOURCE/'protocol.json')
        assert meta['source_registration_sha256']==c.sha(SOURCE/'source_registration.json')
        a=np.load(path,allow_pickle=False).astype(np.float64)
        assert a.shape==(217,128,289)
        if config.startswith('log1p'): a=np.expm1(a)
        assert np.isfinite(a).all()
        arrays.append(np.maximum(a,1.))
    return np.concatenate(arrays,axis=1).transpose(2,0,1).reshape(289*217,384)/1e6

def generate():
    guard()
    assert read(ROOT/'runs/synthetic_checks.json')['passed']
    data=c.Data()
    for config in CONFIGS:
        for o in c.DEV:
            paths=[ROOT/'runs/forecasts'/f'{config}_{name}'/f'{o}.npy' for name in ['mape','five_risk']]
            assert not any(x.exists() for x in paths)
            start=time.perf_counter()
            norm=normalizers(data.values[:o])
            changed=data.values.copy();changed[o:]=changed[o:]*3+123
            assert norm==normalizers(changed[:o])
            inputs=load_draws(config,o)
            predictions,diagnostics=risk_decisions(inputs,norm)
            for name,a in predictions.items():
                path=ROOT/'runs/forecasts'/f'{config}_{name}'/f'{o}.npy'
                path.parent.mkdir(parents=True,exist_ok=True)
                pred=a.reshape(289,217)*1e6
                assert np.isfinite(pred).all() and (pred>=1-1e-9).all()
                np.save(path,pred)
                write(path.with_suffix('.json'),dict(origin=o,config=config,decision=name,sha256=c.sha(path),
                    protocol_sha256=c.sha(ROOT/'protocol.json'),normalizers=norm,prefix_mutation=True,
                    prefix_sha256=hashlib.sha256(data.values[:o].tobytes()).hexdigest(),
                    input_sample_hashes={str(s):c.sha(samples_path(config,o,s)) for s in SEEDS},
                    diagnostics=diagnostics,seconds=time.perf_counter()-start))
            print('DECODED',config,o,diagnostics['iterations'],round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','generate']);args=ap.parse_args()
    globals()[args.command]()
