"""Five fixed complementary mechanisms, fitted strictly on history prefixes."""
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'research_round4_20261012'))
from pilot import Cache, baseline, read, save, sha, row, load_cell217
from common import score_flat, METRICS


def historical_terms(y, p):
    """Per-example contributions to five equally normalized historical losses."""
    ref = score_flat(y, p)
    w = np.full_like(y, 1/ref['MAE']) + 1/(y*(ref['MAPE']/100))
    for name, threshold in [('M3', 3e5), ('M6', 1e6)]:
        mask = y >= threshold
        w += mask/(y*mask.mean()*(ref[name]/100))
    return w, ref['RMSE']**2


def generate(history, origin, names, cache, plan, gpu_dir=HERE/'gpu'):
    assert len(history) == origin
    base, clock, y, past_raw, times, pairs = baseline(cache, history, origin)
    slots = np.arange(origin, origin+289) % 288
    factor = np.exp(clock[slots, None])
    prior_factor = np.exp(clock[times % 288, None])
    prior_pred = past_raw * prior_factor
    c, t = cache.get('chronos', origin), cache.get('timesfm', origin)
    pred, meta = {}, {}
    days = len(times)/288
    w, r2 = historical_terms(y, prior_pred)
    for name in names:
        info = {'fit_last_timestamp_index': int(times.max()), 'fit_unique_timestamps': len(times)}
        if name == 'adaptive_blend':
            origins = sorted({pairs[i][1] for i in times})
            cc = {o:cache.get('chronos',o) for o in origins}
            tt = {o:cache.get('timesfm',o) for o in origins}
            past_c = np.stack([cc[pairs[i][1]][pairs[i][2]] for i in times])
            past_t = np.stack([tt[pairs[i][1]][pairs[i][2]] for i in times])
            def loss(a):
                e = a*prior_factor-y
                return np.mean(w*np.abs(e)+.5*e*e/r2, axis=0)
            lc, lt = loss(past_c), loss(past_t)
            cfg = plan[name]
            weight = .5 + cfg['max_shift']*np.tanh(cfg['skill_temperature']*(lt-lc)/(lt+lc))*days/(days+cfg['prior_days'])
            weight = np.clip(weight, *cfg['weight_bounds'])
            pred[name] = (weight*c+(1-weight)*t)*factor
            info['chronos_weight_min_mean_max'] = [float(weight.min()), float(weight.mean()), float(weight.max())]
            info['weights'] = weight.tolist()
        elif name == 'smooth_clock':
            kernel = np.array(plan[name]['kernel'], dtype=float)
            kernel /= kernel.sum()
            smooth = sum(a*np.roll(clock, i-len(kernel)//2) for i,a in enumerate(kernel))
            mix = plan[name]['mix']
            correction = (1-mix)*clock+mix*smooth
            pred[name] = cache.raw(origin)*np.exp(correction[slots, None])
            info['clock_before_after_std'] = [float(clock.std()), float(correction.std())]
        elif name == 'load_calibration':
            cfg = plan[name]
            groups = np.digitize(prior_pred, cfg['prediction_bin_edges'])
            raw_scales, counts = [], []
            for group in range(len(cfg['prediction_bin_edges'])+1):
                mask = groups == group
                pp, yy, ww = prior_pred[mask], y[mask], w[mask]
                counts.append(int(mask.sum()))
                if not mask.any():
                    raw_scales.append(1.0)
                    continue
                lo, hi = cfg['scale_bounds']
                for _ in range(cfg['bisection_steps']):
                    mid = (lo+hi)/2
                    err = mid*pp-yy
                    derivative = np.mean(ww*np.sign(err)*pp + err*pp/r2)
                    if derivative < 0: lo = mid
                    else: hi = mid
                raw_scales.append((lo+hi)/2)
            scales = 1+cfg['shrink']*(np.array(raw_scales)-1)
            pred[name] = base*scales[np.digitize(base, cfg['prediction_bin_edges'])]
            info.update(raw_scales=raw_scales, shrunk_scales=scales.tolist(), counts=counts)
        elif name in ['chronos_15min', 'total_anchor']:
            p = gpu_dir/f'{origin}.npz'
            provenance = read(gpu_dir/f'{origin}.json')
            assert provenance['history_sha256'] == __import__('hashlib').sha256(history.tobytes()).hexdigest()
            assert sha(p) == provenance['prediction_sha256']
            gpu = np.load(p, allow_pickle=False)
            info['gpu_input_prediction_sha256'] = sha(p)
            if name == 'chronos_15min':
                branch = .5*(gpu['chronos_15min']+t)*factor
                mix = plan[name]['branch_mix']
                pred[name] = (1-mix)*base+mix*branch
            else:
                aggregate = .5*(gpu['chronos_total'].reshape(-1)+t.sum(axis=1))*factor[:,0]
                ratio = np.clip(aggregate/base.sum(axis=1), *plan[name]['ratio_bounds'])
                pred[name] = base*((1-plan[name]['mix'])+plan[name]['mix']*ratio[:,None])
                info['unclipped_total_ratio_min_mean_max'] = [float(z) for z in (np.min(aggregate/base.sum(1)),np.mean(aggregate/base.sum(1)),np.max(aggregate/base.sum(1)))]
        else:
            raise KeyError(name)
        assert pred[name].shape == base.shape and np.isfinite(pred[name]).all() and (pred[name] >= 0).all()
        meta[name] = info
    return base, pred, meta
