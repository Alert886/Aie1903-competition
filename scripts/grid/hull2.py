"""Guaranteed-safe convex mix of officially scored Grid273 files.
For w in simplex: every metric (MAE, MAPE, masked MAPEs) is convex in the prediction -> score(mix) <= sum w_i score_i  (Jensen, exact bound);
RMSE^2(mix) = w' G w exactly (G from official MSEs and pairwise prediction differences).  Maximise the worst relative gain vs R84."""
import numpy as np
from scipy.optimize import minimize
exec(open('/home/claude/w/gwk.py').read().split('# grid weekend')[0])
SPEC = ['grid273_MAPE_ONLY_LSTM_GEO_3SEEDS', 'grid273_MASKED100K_SPECIALIST_20261114', 'grid273_MASKED1E4_SIGMA_DECISION_20261120',
        'grid273_MASKED1E5_SIGMA_DECISION_20261120', 'grid273_FOUR_CORE_AGGRESSIVE_20261112', 'grid273_AGGRESSIVE_CORE_RESEARCH_20261112']
P['GCAND5'] = load('/home/claude/new/grid273_GCAND5_MOE_SEG6_FOURIER_A050_20261120.csv'); GOFF['GCAND5'] = [128187.8269, 559965.9626, 373.1272, 47.7109, 40.8829]
P['GCAND6'] = load('/home/claude/new/grid273_GCAND6_MOE_NO_PEAK_SHRINK_20261121.csv'); GOFF['GCAND6'] = [128069.0839, 555997.5565, 373.1674, 47.7837, 41.0971]
names = [k for k in P if k not in SPEC]; n = len(names)
S = np.array([GOFF[k] for k in names]); mse = S[:, 1] ** 2
D = np.array([[np.mean((P[a] - P[b]) ** 2) for b in names] for a in names]); G = (mse[:, None] + mse[None, :] - D) / 2
R = np.array(GOFF['grid273_R84_R70_ANCHORED_EIGHT_PHASE_HYBRID'])
def scores(w): s = w @ S; s[1] = np.sqrt(max(w @ G @ w, 0)); return s
def gains(w): return (1 - scores(w) / R) * 100
def solve(prio=np.ones(5), cand=None):
    idx = np.arange(n) if cand is None else np.array([names.index(c) for c in cand])
    def unpack(x): w = np.zeros(n); w[idx] = x[:-1]; return w, x[-1]
    cons = [{'type': 'eq', 'fun': lambda x: x[:-1].sum() - 1}]
    for m in range(5): cons.append({'type': 'ineq', 'fun': lambda x, m=m: gains(unpack(x)[0])[m] / prio[m] - x[-1]})
    best = None
    for s in range(20):
        x0 = np.r_[np.random.default_rng(s).dirichlet(np.ones(len(idx))), 0]
        r = minimize(lambda x: -x[-1], x0, constraints=cons, bounds=[(0, 1)] * len(idx) + [(-50, 50)], method='SLSQP', options={'maxiter': 500})
        if r.success and (best is None or r.x[-1] > best.x[-1]): best = r
    w, t = unpack(best.x); return w, t
if __name__ == '__main__':
    print('R84 official', R)
    for k in ['GCAND5','GCAND6']: print(k,'gains',np.round((1-np.array(GOFF[k])/R)*100,3))
    for cand in [['GCAND5','GCAND6'], ['grid273_R84_R70_ANCHORED_EIGHT_PHASE_HYBRID','GCAND5','GCAND6'], None]:
        w, t = solve(cand=cand)
        print('\ncandidates:', cand or 'all comprehensive', ' max-min guaranteed gain %.3f%%' % t)
        for k, v in sorted(zip(names, w), key=lambda z: -z[1]):
            if v > 1e-3: print('   %.3f %s' % (v, k))
        print('   guaranteed scores', np.round(scores(w), 4), ' gains %', np.round(gains(w), 3))

        np.save('/home/claude/w/ghull_w_%d.npy'%(0 if cand is None else len(cand)), w)
    np.save('/home/claude/w/ghull_names.npy', np.array(names))
