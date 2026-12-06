"""Does a system's realized per-cell level error persist into the next day? DEV labels only."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'lstm_scratch'))
from lstm_lab.core import Data, metrics, METRICS, sha, write_json, read_json

H = 289
PREVIOUS = {864: 576, 1008: 720, 1152: 864, 1439: 1152, 1728: 1439}
DEV_CORRECTED = [864, 1008]
SYSTEMS = {
    'fusion_default': 'calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/{o}.npy',
    'pure_bestpure': 'lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy',
}
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
PROBES = [0.25, 0.5]
CLIP = np.log(1.5)
GATE = dict(min_pearson=0.3, probe=0.5, probe_min_gain_percent=0.1, probe_min_metric_wins=3)


def realized_bias(values, system, origin):
    """Mean log(actual/forecast) per cell over the previous origin's rows that are visible before `origin`."""
    prev = PREVIOUS[origin]
    rows = np.arange(prev, min(prev + H, origin))
    forecast = np.load(P / system.format(o=prev), allow_pickle=False)[rows - prev]
    return np.log(values[rows]) - np.log(np.maximum(forecast, 1.0))


def register():
    if (ROOT / 'diagnostic_protocol.json').exists():
        raise SystemExit('already registered')
    write_json(ROOT / 'diagnostic_protocol.json', dict(
        created_unix=time.time(), origins=DEV_CORRECTED, previous=PREVIOUS, systems=SYSTEMS,
        signal='b_c = mean over rows [prev, min(prev+289, origin)) of log(y) - log(max(p_prev,1)); all rows strictly before origin.',
        target='t_c = mean over the 289 future rows of log(y) - log(max(p,1)); uses DEV labels, diagnostic only.',
        probes=PROBES, probe_rule='p * exp(clip(lambda * b_c, +-log1.5)); scored vs the same system on DEV corrected windows.',
        gate=GATE, gate_rule='Continue to a registered fit only if, for a system, pooled Pearson(b, t) >= 0.3 and the lambda=0.5 probe gives mean five-metric gain >= 0.1% with >= 3/5 metric wins.',
        sources={'diagnose.py': sha(ROOT / 'diagnose.py'), 'train_csv': TRAIN_SHA,
                 **{s.format(o=o): sha(P / s.format(o=o)) for s in SYSTEMS.values() for o in [576, 720, 864, 1008]}}))
    print('registered')


def run():
    p = read_json(ROOT / 'diagnostic_protocol.json')
    for name, h in p['sources'].items():
        path = ROOT / name if name == 'diagnose.py' else P / name
        if name != 'train_csv' and sha(path) != h:
            raise SystemExit('changed: ' + name)
    if (ROOT / 'diagnostic.json').exists():
        raise SystemExit('already run')
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    out = {}
    for key, system in SYSTEMS.items():
        bs, ts, probes = [], [], {lam: [] for lam in PROBES}
        for o in DEV_CORRECTED:
            pred = np.load(P / system.format(o=o), allow_pickle=False).astype(np.float64)
            y = data.values[o:o + H]
            b = realized_bias(data.values, system, o).mean(0)
            t = (np.log(y) - np.log(np.maximum(pred, 1.0))).mean(0)
            bs.append(b)
            ts.append(t)
            base = metrics(y, pred)
            for lam in PROBES:
                q = pred * np.exp(np.clip(lam * b, -CLIP, CLIP))[None, :]
                s = metrics(y, q)
                probes[lam].append([s[k] / base[k] for k in METRICS])
        b, t = np.concatenate(bs), np.concatenate(ts)
        slope = float(np.dot(b - b.mean(), t - t.mean()) / np.dot(b - b.mean(), b - b.mean()))
        rows = {}
        for lam, r in probes.items():
            r = np.array(r)
            mean = r.mean(0)
            rows[str(lam)] = dict(mean_gain_percent=float(100 * (1 - r.mean())),
                                  metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
                                  metric_wins=int((mean < 1 - 1e-8).sum()),
                                  fold_gain_percent=(100 * (1 - r.mean(1))).tolist())
        pearson = float(np.corrcoef(b, t)[0, 1])
        per_fold = [float(np.corrcoef(x, z)[0, 1]) for x, z in zip(bs, ts)]
        probe = rows[str(GATE['probe'])]
        passed = (pearson >= GATE['min_pearson'] and probe['mean_gain_percent'] >= GATE['probe_min_gain_percent']
                  and probe['metric_wins'] >= GATE['probe_min_metric_wins'])
        out[key] = dict(pearson=pearson, pearson_per_fold=per_fold, ols_slope=slope,
                        bias_sd=float(b.std()), target_sd=float(t.std()), probes=rows, passed=bool(passed))
        print(key, 'pearson', round(pearson, 4), [round(v, 4) for v in per_fold], 'slope', round(slope, 4),
              {lam: (round(v['mean_gain_percent'], 4), v['metric_wins']) for lam, v in rows.items()},
              'PASS' if passed else 'fail')
    write_json(ROOT / 'diagnostic.json', dict(protocol_sha256=sha(ROOT / 'diagnostic_protocol.json'), systems=out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'run'])
    {'register': register, 'run': run}[ap.parse_args().mode]()
