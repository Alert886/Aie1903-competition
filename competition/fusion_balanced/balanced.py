"""Development-only bounded ensemble fitting with all-metric minimax constraints."""
from pathlib import Path
import argparse, hashlib, json, platform, sys, time, os
from contextlib import nullcontext
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
NEXT = ROOT.parent / 'fusion_next'
FRONT = ROOT.parent / 'fusion_frontier'
sys.path.insert(0, str(FRONT))
from common import Data, metrics, METRICS, DEV, CONFIRM, sha

STRUCTURES = ['joint3', 'joint5', 'sign3', 'volatility3']
PENALTIES = [0.001, 0.03, 0.3]
ALL = sorted(DEV + CONFIRM)
TREE = 'log_l1_l7_n300'
NEURAL = 'cycle_lstm_l144_q0.4_m0.25_k73'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, content):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding='utf-8')


def files(origin):
    return {
        'baseline': FRONT / f'runs/final_models/{origin}/candidate.npy',
        'tradeoff': NEXT / f'runs/tradeoff/seed42/{origin}.npy',
        'tree': NEXT / f'runs/selected_tree/{origin}/{TREE}.npy',
        'neural': NEXT / f'runs/neural/{NEURAL}/seed42/{origin}/prediction0600.npy',
    }


def inputs(origin):
    registration = read(ROOT / 'protocol.json')
    paths = files(origin)
    arrays = {}
    for name, p in paths.items():
        assert sha(p) == registration['input_sha256'][str(origin)][name], (origin, name)
        a = np.load(p, allow_pickle=False)
        assert a.shape == (289, 217) and np.isfinite(a).all() and (a >= 0).all()
        arrays[name] = a
    return arrays


def hats(base):
    knots = np.log([5e4, 1.5e5, 3e5, 1e6, 3e6])
    v = np.clip(np.log(np.maximum(base, 1)), knots[0], knots[-1])
    out = []
    for k in range(len(knots)):
        left = (v - knots[k-1]) / (knots[k] - knots[k-1]) if k else np.ones_like(v)
        right = (knots[k+1] - v) / (knots[k+1] - knots[k]) if k < len(knots)-1 else np.ones_like(v)
        out.append(np.maximum(0, np.minimum(left, right)))
    return np.stack(out, -1)


def design(origin, structure, history=None):
    """No future observations enter prediction features. Member predictions are frozen inputs."""
    p = inputs(origin); base = p['baseline']; load = hats(base)
    groups = load if structure == 'joint5' else np.eye(3)[np.digitize(base, [3e5, 1e6])]
    cols = []; names = []
    if history is None:
        history = Data().values[:origin].copy()
    assert len(history) == origin
    history = np.ascontiguousarray(history, dtype=np.float64)
    if structure == 'volatility3':
        vol = np.std(np.diff(np.log1p(history[-288:]), axis=0), axis=0)
        qlo, qhi = np.quantile(vol, [.2, .8])
        high = np.clip((vol - qlo) / max(qhi-qlo, 1e-6), 0, 1)[None, :, None]
    for member in ['tree', 'neural']:
        delta = np.expm1(np.log1p(base) + np.clip(np.log1p(p[member])-np.log1p(base), -np.log(1.5), np.log(1.5))) - base
        gates = [('all', np.ones((*base.shape, 1)))]
        if structure == 'sign3':
            gates = [('lower', (delta <= 0)[..., None]), ('upper', (delta > 0)[..., None])]
        if structure == 'volatility3':
            gates = [('lowvol', 1-high), ('highvol', high)]
        for tag, gate in gates:
            for k in range(groups.shape[-1]):
                cols.append(delta * groups[..., k] * gate[..., 0])
                names.append(f'{member}_{tag}_load{k}')
    mix_count = len(cols)
    for k in range(5):
        cols.append(base * load[..., k]); names.append(f'calibration_load{k}')
    d = np.stack(cols, -1)
    return base, d, names, mix_count


def report(predictions, origins):
    data = Data(); rows = []
    for o in origins:
        y = data.values[o:o+289]; p = predictions[o]
        assert p.shape == (289, 217) and np.isfinite(p).all() and (p >= 0).all()
        m = metrics(y, p); inp = inputs(o)
        row = {'origin': o, 'metrics': m}
        for reference in ['baseline', 'tradeoff']:
            r = metrics(y, inp[reference]); ratios = np.array([m[k]/r[k] for k in METRICS])
            row[reference] = {'metrics': r, 'ratios': ratios.tolist(), 'wins': int((ratios < 1).sum()),
                'mean_gain_percent': float(100*(1-ratios.mean())), 'weakest_gain_percent': float(100*(1-ratios.max()))}
        rows.append(row)
    result = {'folds': rows}
    for ref in ['baseline', 'tradeoff']:
        ratios = np.array([r[ref]['ratios'] for r in rows])
        result[ref] = {'all_five': bool((ratios < 1).all()), 'four_each': bool(((ratios < 1).sum(1) >= 4).all() and ratios.max() <= 1.02),
            'mean_gain_percent': float(100*(1-ratios.mean())), 'weakest_gain_percent': float(100*(1-ratios.max())),
            'metric_gain_percent': dict(zip(METRICS, (100*(1-ratios.mean(0))).tolist()))}
    result['dual_five'] = result['baseline']['all_five'] and result['tradeoff']['all_five']
    return result


class Scores:
    def __init__(self, y, base, deltas, ref):
        self.y = y.reshape(3, -1) / 1e6; self.base = base.reshape(3, -1) / 1e6
        self.d = deltas.reshape(3, -1, deltas.shape[-1]) / 1e6
        self.ref = ref.copy(); self.ref[:, :2] /= 1e6
        self.n = self.y.shape[1]; self.weights = np.zeros((3, 4, self.n))
        self.weights[:, 0] = 1/self.n
        self.weights[:, 1] = 100/self.y/self.n
        for i in range(3):
            for j, threshold in enumerate([.3, 1.]):
                mask = self.y[i] >= threshold
                self.weights[i, 2+j, mask] = 100/self.y[i, mask]/mask.sum()
        self.cache = None

    def __call__(self, x):
        if self.cache is not None and np.array_equal(x, self.cache[0]):
            return self.cache[1]
        pred = self.base + self.d @ x; error = pred-self.y
        a = np.abs(error); s = np.sign(error); rmse = np.sqrt((error**2).mean(1))
        vals = np.einsum('fmN,fN->fm', self.weights, a)
        abs_grad = np.stack([(self.weights[i]*s[i]) @ self.d[i] for i in range(3)])
        r = np.column_stack([vals[:, 0], rmse, vals[:, 1:]]) / self.ref
        rg = np.stack([(error[i] @ self.d[i])/self.n/rmse[i] for i in range(3)])
        g = np.concatenate([abs_grad[:, :1], rg[:, None], abs_grad[:, 1:]], 1) / self.ref[..., None]
        self.cache = (x.copy(), (r, g)); return r, g


def register():
    path = ROOT / 'protocol.json'
    assert not path.exists(), 'Registration is immutable; do not overwrite.'
    registration = {
        'created_unix': time.time(), 'development_origins': DEV, 'confirmation_origins': CONFIRM,
        'structures': STRUCTURES, 'penalties': PENALTIES, 'references': ['dual_minimum', 'baseline'],
        'maximum_configurations': 24, 'maximum_frozen_candidates': 3,
        'members': [TREE, NEURAL + '@600 seed42'],
        'constraint': 'Maximize the minimum relative improvement across every development origin and all five metrics. Primary series uses per-metric minimum error of baseline and previous tradeoff; secondary series baseline only.',
        'bounds': 'Each branch/load/sign/volatility mixing weight in [0, .3]; calibration in [-.08, .08]. Gates nonnegative and sum to one per branch, combined branch weight <= .6.',
        'selection': 'Candidate 1 highest dual-reference development minimum improvement; candidate 2 highest baseline minimum improvement; candidate 3 highest baseline mean improvement among all-five qualified recipes with a distinct structure. Dedupe recipes by development predictions. If no all-five recipe, retain best margin failures without weakening constraints. At most three recipes then a single confirmation command; no confirmation-driven refitting.',
        'history_previously_exposed': True, 'independent_holdout': False,
        'interpretation': 'These overlapping historical windows were previously used repeatedly; conclusions are exploratory and do not establish hidden-test improvement.',
        'input_sha256': {str(o): {k: sha(p) for k,p in files(o).items()} for o in [*ALL, 1728]},
        'data_fingerprint': Data().fingerprint, 'source_sha256': sha(__file__),
        'sources': [
            {'url': 'https://www.sciencedirect.com/science/article/pii/S0304407603002690', 'use': 'Loss-specific forecast combination weights; motivates checking five losses jointly rather than assuming MSE-optimal weights suit MAPE.'},
            {'url': 'https://arxiv.org/abs/2310.20545', 'use': 'Accuracy/diversity and feature-dependent combinations; only broad motivation, not paper reproduction.'},
            {'url': 'https://arxiv.org/abs/2601.09999', 'use': 'Observed-past residual correction; motivates finite prefix-only corrections. No future residuals.'},
        ],
    }
    write(path, registration)
    write(ROOT/'environment.json', {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__, 'scipy': __import__('scipy').__version__})


def fit(structure, penalty, reference):
    data = Data(); features = [design(o, structure, data.values[:o]) for o in DEV]
    base = np.stack([f[0] for f in features]); d = np.stack([f[1] for f in features]); n = d.shape[-1]
    y = np.stack([data.values[o:o+289] for o in DEV])
    ref = np.array([[metrics(y[i], inputs(o)['baseline'])[k] for k in METRICS] for i,o in enumerate(DEV)])
    if reference == 'dual_minimum':
        ref = np.minimum(ref, np.array([[metrics(y[i], inputs(o)['tradeoff'])[k] for k in METRICS] for i,o in enumerate(DEV)]))
    scores = Scores(y, base, d, ref)
    def fun(z):
        r,g = scores(z[:-1]); x=z[:-1]
        return -z[-1] + penalty*np.mean(x*x) + .02*r.mean(), np.r_[2*penalty*x/n + .02*g.mean((0,1)), -1]
    def cons(z):
        r,g = scores(z[:-1]); return (1-r-z[-1]).ravel()
    def jac(z):
        r,g = scores(z[:-1]); return np.c_[-g.reshape(-1,n), -np.ones(15)]
    mix_count = features[0][3]; bounds = [(0,.3)]*mix_count + [(-.08,.08)]*5 + [(-.05,.03)]
    start=time.perf_counter()
    opt = minimize(fun, np.r_[np.zeros(n), -.01], jac=True, method='SLSQP', bounds=bounds,
        constraints=[{'type':'ineq', 'fun':cons, 'jac':jac}], options={'maxiter':160,'ftol':1e-10})
    ps={o:np.maximum(base[i]+d[i]@opt.x[:-1],0) for i,o in enumerate(DEV)}
    name=f'{structure}_{reference}_p{penalty}'
    out=ROOT/'runs/development'/name; out.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items(): np.save(out/f'{o}.npy',p)
    result=report(ps,DEV); result.update(name=name, structure=structure, penalty=penalty, reference=reference,
        coefficients=opt.x[:-1].tolist(), feature_names=features[0][2], tau=float(opt.x[-1]),
        optimizer_success=bool(opt.success), optimizer_message=str(opt.message), iterations=int(opt.nit),
        seconds=time.perf_counter()-start, source_sha256=sha(__file__))
    write(out/'result.json', result)
    print(name, 'dual5',result['dual_five'],'base5',result['baseline']['all_five'],
        'base gain%',round(result['baseline']['mean_gain_percent'],5), 'margin%',round(result['baseline']['weakest_gain_percent'],5),
        'dual margin%',round(min(result[r]['weakest_gain_percent'] for r in ['baseline','tradeoff']),5),
        'seconds',round(result['seconds'],2), flush=True)
    return result


def search():
    reg=read(ROOT/'protocol.json'); assert reg['source_sha256']==sha(__file__)
    assert not (ROOT/'runs/frozen.json').exists()
    rows=[]
    with nullcontext():
        for structure in STRUCTURES:
            for reference in reg['references']:
                for penalty in PENALTIES:
                    target=ROOT/f'runs/development/{structure}_{reference}_p{penalty}/result.json'
                    rows.append(read(target) if target.exists() else fit(structure,penalty,reference))
                    write(ROOT/'runs/screen.json',rows)


def freeze():
    path=ROOT/'runs/frozen.json'; assert not path.exists()
    rows=read(ROOT/'runs/screen.json'); assert len(rows)==24
    candidates=[]
    def unique(r):
        p=np.load(ROOT/f'runs/development/{r["name"]}/720.npy')
        return not any(np.allclose(p,np.load(ROOT/f'runs/development/{s["name"]}/720.npy'),rtol=1e-9,atol=1e-3) for s in candidates)
    def add(pool, key, distinct_structure=False):
        for r in sorted(pool,key=key):
            if unique(r) and (not distinct_structure or r['structure'] not in [x['structure'] for x in candidates]):
                candidates.append(r); break
    add(rows,lambda r:(not r['dual_five'],-min(r[k]['weakest_gain_percent'] for k in ['baseline','tradeoff']),-r['baseline']['mean_gain_percent']))
    add(rows,lambda r:(not r['baseline']['all_five'],-r['baseline']['weakest_gain_percent'],-r['baseline']['mean_gain_percent']))
    add([r for r in rows if r['baseline']['all_five']],lambda r:-r['baseline']['mean_gain_percent'],True)
    write(path, {'selected': candidates, 'source_sha256':sha(__file__), 'protocol_sha256':sha(ROOT/'protocol.json'), 'frozen_unix':time.time()})
    print('FROZEN',[r['name'] for r in candidates],flush=True)


def predict(recipe, origin):
    base,d,names,_=design(origin,recipe['structure'])
    assert names==recipe['feature_names']
    return np.maximum(base+d@np.asarray(recipe['coefficients']),0)


def confirm():
    target=ROOT/'runs/confirmation.json'; assert not target.exists(), 'Confirmation runs once.'
    frozen=read(ROOT/'runs/frozen.json'); assert frozen['source_sha256']==sha(__file__)
    assert frozen['protocol_sha256']==sha(ROOT/'protocol.json')
    rows=[]
    for recipe in frozen['selected']:
        ps={o:predict(recipe,o) for o in CONFIRM}; out=ROOT/'runs/confirmation'/recipe['name'];out.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(out/f'{o}.npy',p)
        row={'name':recipe['name'],'confirmation':report(ps,CONFIRM)}
        ps.update({o:np.load(ROOT/f'runs/development/{recipe["name"]}/{o}.npy') for o in DEV})
        row['all_six']=report(ps,ALL);rows.append(row)
        print('CONFIRM',row['name'],row['all_six']['baseline'],row['all_six']['tradeoff'],flush=True)
    write(target,{'results':rows,'source_sha256':sha(__file__),'frozen_sha256':sha(ROOT/'runs/frozen.json'),'time_unix':time.time()})


def verify():
    data=Data();checks=[]
    for structure in STRUCTURES:
        base,d,names,count=design(DEV[0],structure,data.values[:DEV[0]])
        changed=data.values.copy();changed[DEV[0]:]*=100
        b2,d2,_,_=design(DEV[0],structure,changed[:DEV[0]])
        assert np.array_equal(base,b2) and np.array_equal(d,d2)
        y=np.stack([data.values[o:o+289] for o in DEV]);fs=[design(o,structure,data.values[:o]) for o in DEV]
        bs=np.stack([f[0] for f in fs]);ds=np.stack([f[1] for f in fs]);ref=np.array([[metrics(y[i],bs[i])[k] for k in METRICS] for i in range(3)])
        score=Scores(y,bs,ds,ref);x=np.linspace(.001,.01,ds.shape[-1]);r,g=score(x)
        exact=np.array([[metrics(y[i],bs[i]+ds[i]@x)[k] for k in METRICS] for i in range(3)])/ref
        np.testing.assert_allclose(r,exact,rtol=1e-12,atol=1e-12)
        j=0;eps=1e-7;up=x.copy();down=x.copy();up[j]+=eps;down[j]-=eps
        finite=(score(up)[0]-score(down)[0])/(2*eps)
        assert np.max(np.abs(finite-g[:,:,j]))<1e-5
        checks.append({'structure':structure,'prefix_invariant':True,'metric_exact':True,'gradient_max_abs_error':float(np.max(np.abs(finite-g[:,:,j])))})
    write(ROOT/'runs/verification.json',checks);print('VERIFY OK',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','verify','search','freeze','confirm']);args=parser.parse_args()
    globals()[args.command]()
