"""Reproduce the external ZIP experts and test protected micro-flow fusion on Grid 273."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


HORIZON = 289
DAY = 288
DEV = (576, 1008)
LOCKED = 1439
FINAL = 1728
BASE = 'round24_dual_20261103/runs/adaptive_scale1_l20.005'
SECONDARY = 'round16_grid273_20261102/support/regime_blocks_p0.001_clock_support'
NAMES = ('MAE', 'RMSE', 'MAPE', 'MAPE_ge_10000', 'MAPE_ge_100000')
STRENGTHS = (.55, .90)
CAPS = (20000., 50000.)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def metrics(y, p):
    e = abs(y - p)
    masks = (y > 0, y >= 10000, y >= 100000)
    return np.array([e.mean(), np.sqrt(np.mean(e**2)),
                     *[100 * np.mean(e[m] / y[m]) for m in masks]])


def score(y, p, baseline):
    v = metrics(y, p)
    b = metrics(y, baseline)
    gains = 100 * (1 - v / b)
    protected = gains[[0, 1, 3, 4]]
    qualifies = gains[2] >= 8 and gains.mean() >= 1 and protected.min() >= -.40
    return dict(metrics=dict(zip(NAMES, v)), reference=dict(zip(NAMES, b)),
                gains_pct=dict(zip(NAMES, gains)), mean_gain_pct=float(gains.mean()), qualified=bool(qualifies))


def zip_forecasts(history):
    """The package's 3-day mean and per-grid log Ridge, solved in batches."""
    assert len(history) > DAY + 2
    days = min(len(history) // DAY, 3)
    profile = history[-DAY * days:].reshape(days, DAY, -1).mean(0)
    daily = profile[np.arange(HORIZON) % DAY]
    z = np.log1p(history)
    x = np.stack([z[DAY - 1:-1], z[DAY - 2:-2], z[:-DAY]], axis=-1).transpose(1, 0, 2)
    target = z[DAY:].T
    mean_x, mean_y = x.mean(1), target.mean(1)
    centered = x - mean_x[:, None]
    gram = centered.transpose(0, 2, 1) @ centered
    rhs = centered.transpose(0, 2, 1) @ (target - mean_y[:, None])[..., None]
    coefficients = np.linalg.solve(gram + np.eye(3), rhs)[..., 0]
    intercept = mean_y - np.sum(mean_x * coefficients, axis=1)
    generated = np.empty((len(z) + HORIZON, z.shape[1]))
    generated[:len(z)] = z
    for i in range(len(z), len(generated)):
        lag = np.stack([generated[i - 1], generated[i - 2], generated[i - DAY]], axis=-1)
        generated[i] = intercept + (lag * coefficients).sum(-1)
    ridge = np.maximum(np.expm1(generated[-HORIZON:]), 0)
    return daily, ridge


def historical_design(prefix, origin, parent_index, with_zip=True):
    prefix = np.ascontiguousarray(prefix, dtype=np.float64)
    n, cells = prefix.shape
    lead = np.arange(HORIZON)
    clock = (origin + lead) % DAY
    phase = 2 * np.pi * (clock - 2) / DAY
    shape = (HORIZON, cells)
    features = [np.broadcast_to(x[:, None], shape) for x in (lead / DAY, np.sin(phase), np.cos(phase),
                np.sin(2 * phase), np.cos(2 * phase))]
    z = np.log1p(prefix)
    local_median, micro, zero, high, inverse = [], [], [], [], []
    for t in clock:
        distance = abs(np.arange(n) % DAY - t)
        history = prefix[np.minimum(distance, DAY - distance) <= 6]
        local_median.append(np.log1p(np.median(history, axis=0)))
        micro.append(((history > 0) & (history < 1000)).mean(0))
        zero.append((history == 0).mean(0))
        high.append((history >= 10000).mean(0))
        inverse.append((np.where(history > 0, 1 / np.maximum(history, 1), 0)).mean(0))
    features.extend(np.asarray(x) for x in (local_median, micro, zero, high, inverse))
    for lag in (1, 2, 3):
        index = n - DAY * lag + lead % DAY
        features.append(np.where(index[:, None] >= 0, z[np.maximum(index, 0)], np.nan))
    for width in (12, 72, DAY):
        values = prefix[-width:]
        fields = (z[-width:].mean(0), (values == 0).mean(0), ((values > 0) & (values < 1000)).mean(0))
        features.extend(np.broadcast_to(field, shape) for field in fields)
    parent = np.zeros((n, int(parent_index.max()) + 1))
    for group in np.unique(parent_index):
        parent[:, group] = prefix[:, parent_index == group].sum(1)
    features.extend([np.log1p(parent[n - DAY + lead % DAY][:, parent_index]),
                     np.broadcast_to(np.log1p(parent[-24:].mean(0)[parent_index]), shape)])
    own_count = len(features)
    experts = zip_forecasts(prefix) if with_zip else None
    if with_zip:
        daily, ridge = experts
        features.extend([np.log1p(daily), np.log1p(ridge), np.log1p(ridge) - np.log1p(daily)])
    return np.stack(features, axis=-1).astype(np.float32), own_count, experts


def examples(prefix, parent):
    starts = range(312, len(prefix) - 47, 48)
    blocks, values, times = [], [], []
    for index, start in enumerate(starts):
        end = min(start + HORIZON, len(prefix))
        lead = np.arange(index % 3, end - start, 3)
        features, width, _ = historical_design(prefix[:start], start, parent)
        blocks.append(features[lead].reshape(-1, features.shape[-1]))
        target_index = start + lead
        values.append(prefix[target_index].ravel())
        times.extend(target_index)
    times = np.asarray(times)
    assert times.max() < len(prefix)
    weight = np.exp((times - len(prefix)) / 576) / np.bincount(times)[times]
    weights = np.repeat(weight, prefix.shape[1])
    return np.concatenate(blocks), np.concatenate(values), weights, width, int(times.max())


def fit_predict(x, y, w, future, width, path, name):
    params = dict(n_estimators=84, learning_rate=.075, num_leaves=23, min_child_samples=120,
                  reg_lambda=4., random_state=42, n_jobs=6, verbosity=-1, deterministic=True, force_col_wise=True)
    x = x[:, :width]
    future = future[:, :width]
    regimes = np.where(y == 0, 0, np.where(y < 1000, 1, np.where(y < 10000, 2, 3)))
    classifier = lgb.LGBMClassifier(objective='multiclass', **params)
    classifier.fit(x, regimes, sample_weight=w)
    assert list(classifier.classes_) == [0, 1, 2, 3]
    positive = y > 0
    inverse = w[positive] / y[positive]
    inverse /= inverse.mean()
    quantile = lgb.LGBMRegressor(objective='quantile', alpha=.5, **params)
    quantile.fit(x[positive], np.log1p(y[positive]), sample_weight=inverse)
    probability = classifier.booster_.predict(future, num_threads=6)
    median = np.maximum(np.expm1(quantile.booster_.predict(future, num_threads=6)), 0)
    for kind, fitted, predicted in [('regimes', classifier, probability), ('mape_median', quantile, np.log1p(median))]:
        saved = path / f'{name}_{kind}.txt'
        fitted.booster_.save_model(str(saved))
        check = lgb.Booster(model_file=str(saved)).predict(future, num_threads=6)
        np.testing.assert_allclose(check, predicted, rtol=1e-12, atol=1e-10)
    return probability.reshape(HORIZON, -1, 4), median.reshape(HORIZON, -1)


def proposals(p, daily, ridge, experts):
    pool = {'zip_daily': daily, 'zip_ridge': ridge, 'zip_equal': (daily + ridge) / 2}
    for name, expert in list(pool.items()):
        pool[f'{name}_direct_10pct'] = .9 * p + .1 * expert
        high = np.clip((p - 100000) / (p + 100000), 0, 1)
        pool[f'{name}_peak_15pct'] = p + .15 * high * np.clip(expert - p, -.3 * p, .3 * p)
    for mode, (probability, median) in experts.items():
        small = np.clip((probability[..., 1] - .08) / .42, 0, 1)
        protect = (1 - probability[..., 3])**2
        for cap in CAPS:
            gate = small * protect * np.clip(1 - p / cap, 0, 1)
            for strength in STRENGTHS:
                name = f'{mode}_micro_{int(cap)}_{strength}'
                pool[name] = p + strength * gate * (np.minimum(p, median) - p)
    return pool


def run_origin(y, parent, o, anchor, output):
    started = time.perf_counter()
    out = output / str(o)
    out.mkdir()
    prefix = y[:o]
    future, width, (daily, ridge) = historical_design(prefix, o, parent)
    x, target, w, own_width, last_label = examples(prefix, parent)
    assert own_width == width and last_label < o
    experts = {}
    matrix = future.reshape(-1, future.shape[-1])
    for name, columns in [('history_only', width), ('with_zip', future.shape[-1])]:
        experts[name] = fit_predict(x, target, w, matrix, columns, out, name)
        print(o, name, len(target), round(time.perf_counter()-started, 2), flush=True)
    candidates = proposals(anchor, daily, ridge, experts)
    np.savez_compressed(out / 'predictions.npz', reference=anchor, **candidates)
    for name, (probability, median) in experts.items():
        np.savez_compressed(out / f'{name}_outputs.npz', probability=probability, median=median)
    write(out / 'audit.json', dict(origin=o, last_training_label=last_label, rows=len(target),
          own_feature_count=width, with_zip_feature_count=future.shape[-1],
          model_hashes={p.name: sha(p) for p in sorted(out.glob('*.txt'))}))
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--zip-copy', type=Path, required=True)
    parser.add_argument('--r24', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    train_file = args.data / 'grid_train.csv'
    train = pd.read_csv(train_file)
    assert train.equals(pd.read_csv(args.zip_copy / 'data/official_repository/grid_273/grid_train.csv'))
    assert train.equals(pd.read_csv(args.r24 / 'portal_routes_20261031/data/grid273/grid_train.csv'))
    y = train.iloc[:, 1:].to_numpy(float)
    template = pd.read_csv(args.data / 'grid_test.csv')
    membership = pd.read_csv(args.data / 'grid_cell_membership.csv').set_index('grid_id')
    parent, _ = pd.factorize(membership.loc[train.columns[1:], 'cell_id'])
    origins = (*DEV, LOCKED, FINAL)
    refs = {o: np.load(args.r24 / BASE / f'prediction_{o}.npy') for o in origins}
    final_ref = pd.read_csv(args.r24 / 'round24_dual_20261103/submissions/grid273_MAE_RMSE_ROUND24.csv')
    assert final_ref.timestamp.equals(template.timestamp) and final_ref.columns.equals(template.columns)
    np.testing.assert_allclose(final_ref.iloc[:, 1:], refs[FINAL], rtol=1e-12, atol=1e-7)
    write(args.output / 'plan.json', dict(source_sha256=sha(Path(__file__)), train_sha256=sha(train_file),
        reference=BASE, reference_sha256={o: sha(args.r24/BASE/f'prediction_{o}.npy') for o in origins},
        development=DEV, locked=LOCKED, history_stride=48, target_stride=3, strengths=STRENGTHS, caps=CAPS,
        selection='MAPE reduction >=8%, mean relative reduction >=1%, and remaining metrics regress no more than .40%. Require positive mean reduction in each development window. Open locked day once.',
        benchmark_limit='R24 cache available; no R70/R84 matched prefix cache.',
        history_previously_exposed=True, official_scores_used_in_fitting=False, automatic_submission=False))
    package = args.zip_copy / 'outputs/grid_273/classical'
    for name, expected in zip(('daily_mean_3d', 'ridge_recursive'), zip_forecasts(y)):
        path = package / f'submission_{name}.csv'
        provided = pd.read_csv(path)
        assert provided.columns.equals(template.columns) and provided.timestamp.equals(template.timestamp)
        np.testing.assert_allclose(provided.iloc[:, 1:], expected, rtol=1e-10, atol=1e-5)
    outputs = {o: run_origin(y, parent, o, refs[o], args.output) for o in DEV}
    truth = np.concatenate([y[o:o + HORIZON] for o in DEV])
    baseline = np.concatenate([refs[o] for o in DEV])
    rows = {}
    for name in outputs[DEV[0]]:
        row = score(truth, np.concatenate([outputs[o][name] for o in DEV]), baseline)
        row['windows'] = {o: score(y[o:o + HORIZON], outputs[o][name], refs[o]) for o in DEV}
        rows[name] = row
    ranked = sorted(rows, key=lambda name: rows[name]['mean_gain_pct'], reverse=True)
    selected = next((name for name in ranked if rows[name]['qualified'] and
                     min(v['mean_gain_pct'] for v in rows[name]['windows'].values()) > 0), None)
    write(args.output / 'frozen_selection.json', dict(selected=selected, ranking=ranked, development=rows,
        zip_formal_reproduction=True, locked_scores_read=False))
    result = dict(selected=selected, locked_evaluated=False, official_submission=False)
    if selected:
        lock_predictions = run_origin(y, parent, LOCKED, refs[LOCKED], args.output)
        frozen = score(y[LOCKED:], lock_predictions[selected], refs[LOCKED])
        secondary = np.load(args.r24 / SECONDARY / f'prediction_{LOCKED}.npy')
        result.update(locked_evaluated=True, locked=frozen,
                      locked_vs_r16=score(y[LOCKED:], lock_predictions[selected], secondary))
        if frozen['qualified']:
            final = run_origin(y, parent, FINAL, refs[FINAL], args.output)[selected]
            assert final.shape == (289, 273) and np.isfinite(final).all() and (final >= 0).all()
            template.iloc[:, 1:] = final
            path = args.output / 'GRID273_R24_MICRO_FUSION_RESEARCH.csv'
            template.to_csv(path, index=False, float_format='%.10f')
            loaded = pd.read_csv(path)
            assert loaded.timestamp.equals(template.timestamp) and loaded.columns.equals(template.columns)
            np.testing.assert_allclose(loaded.iloc[:, 1:], final, rtol=1e-12, atol=1e-7)
            result['csv_sha256'] = sha(path)
    write(args.output / 'result.json', result)
    for name in ranked[:10]:
        print(name, round(rows[name]['mean_gain_pct'], 4), [round(float(v), 4) for v in rows[name]['gains_pct'].values()],
              rows[name]['qualified'])
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
