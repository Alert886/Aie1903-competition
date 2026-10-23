"""Independent, read-only verification of the single recovered legacy recipe."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ORIGINS = [576, 720, 864, 1008, 1152, 1439]
KEYS = ['MAE', 'RMSE', 'MAPE', 'M3', 'M6']
ANCHOR = PROJECT / 'foundation_subspace_20261020/runs/final/matched_mean_exclude_M6'
OLD = PROJECT / 'accuracy_seed_next/runs/objective_blend/equal_average'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scores(actual, predicted):
    difference = predicted.ravel() - actual.ravel()
    target = actual.ravel()
    absolute = np.abs(difference)
    relative = absolute / target
    return np.array([np.sum(absolute) / target.size,
                     np.sqrt(np.dot(difference, difference) / target.size),
                     100 * np.sum(relative) / target.size,
                     100 * np.sum(relative[target >= 300000]) / np.sum(target >= 300000),
                     100 * np.sum(relative[target >= 1000000]) / np.sum(target >= 1000000)])


def reconstruct(prefix, origin, reference):
    # Actual timestamps supply the seasonal groups, independently of index lags.
    stamps = pd.date_range('2024-11-30 23:00', periods=origin + 289, freq='5min')
    minute = stamps.hour * 60 + stamps.minute
    seasonal = []
    for clock in minute[origin:]:
        observed = np.flatnonzero(minute[:origin] == clock)[::-1]
        assert len(observed) and observed.max() < origin
        seasonal.append(np.exp(np.mean(np.log(prefix[observed]), axis=0)))
    seasonal = np.asarray(seasonal)
    np.testing.assert_array_equal(seasonal[0], seasonal[288])
    # Preserve the old phase: nominal 10/19 correspond to actual 09/18.
    legacy_hour = ((minute[origin:].to_numpy() / 60) + 1) % 24
    peaks = np.exp(-(legacy_hour - 10)**2 / (2 * 2.5**2))
    peaks += np.exp(-(legacy_hour - 19)**2 / (2 * 2.5**2))
    gate = np.clip(peaks / peaks.max(), 0, 1)
    level = np.mean(reference, axis=1)
    gate *= level >= np.median(level)
    result = np.expm1(np.log1p(reference) + .08 * gate[:, None] *
                     (np.log1p(seasonal) - np.log1p(reference)))
    return np.maximum(result, 0) * .999, seasonal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=PROJECT/'lstm_scratch/data')
    parser.add_argument('--legacy-root', type=Path, default=PROJECT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    registration = read(HERE/'registration.json')
    report = read(HERE/'audit_result.json')
    assert sha(HERE/'registration.json') == report['registration_sha256']
    assert sha(HERE/'replay.py') == registration['source_sha256']
    for name, digest in registration['original_sources'].items():
        assert sha(args.legacy_root/name) == digest, name
    for kind in ['train', 'test']:
        assert sha(args.data_dir/f'cell_217_{kind}.csv') == registration['data'][kind+'_sha256']
    frame = pd.read_csv(args.data_dir/'cell_217_train.csv')
    data = frame.iloc[:, 1:].to_numpy(dtype=float)
    assert data.shape == (1728, 217) and np.isfinite(data).all() and (data > 0).all()
    ratios, old_ratios, checks = [], [], []
    for origin in ORIGINS + [1728]:
        assert sha(ANCHOR/f'{origin}.npy') == registration['baseline_predictions'][str(origin)]
        item = report['predictions'][str(origin)]
        assert sha(PROJECT/item['path']) == item['sha256']
        base = np.load(ANCHOR/f'{origin}.npy', allow_pickle=False)
        prediction = np.load(PROJECT/item['path'], allow_pickle=False)
        rebuilt, seasonal = reconstruct(data[:origin], origin, base)
        np.testing.assert_allclose(rebuilt, prediction, rtol=1e-14, atol=1e-7)
        assert np.isfinite(prediction).all() and (prediction >= 0).all()
        # Function accepts only the prefix; extra future rows cannot be accessed.
        corrupted = data.copy(); corrupted[origin:] = 1e30
        np.testing.assert_array_equal(reconstruct(corrupted[:origin], origin, base)[0], rebuilt)
        checks.append(dict(origin=origin, formula=True, prefix_only=True, lag289=True))
        if origin != 1728:
            actual = data[origin:origin+289]
            ratios.append(scores(actual, prediction) / scores(actual, base))
            old_ratios.append(scores(actual, prediction) / scores(actual, np.load(OLD/f'{origin}.npy', allow_pickle=False)))
    ratios = np.asarray(ratios)
    old_ratios = np.asarray(old_ratios)
    np.testing.assert_allclose(ratios, report['current']['all']['ratios'], rtol=0, atol=2e-12)
    np.testing.assert_allclose(old_ratios, report['target']['ratios'], rtol=0, atol=2e-12)
    mean_ratios = ratios.mean(axis=0)
    qualified = (sum(mean_ratios < 1-1e-8) >= 4 and
                 sum(ratios.mean(axis=1) < 1-1e-8) > 3 and
                 ratios.mean() < 1-1e-8 and ratios.max() <= 1.02+1e-8)
    assert qualified and report['qualifies']
    csv_path = HERE/'runs/candidate_official.csv'
    assert sha(csv_path) == report['official_csv']['sha256'] == report['official_csv']['legacy_sha256']
    csv = pd.read_csv(csv_path)
    assert csv.columns.tolist() == frame.columns.tolist() and csv.shape == (289, 218)
    np.testing.assert_array_equal(pd.to_datetime(csv.iloc[:, 0]), pd.date_range('2024-12-06 23:00', periods=289, freq='5min'))
    np.testing.assert_allclose(csv.iloc[:, 1:], np.load(HERE/'runs/1728.npy'), rtol=1e-14, atol=1e-7)
    result = dict(passed=True, qualifies=bool(qualified), independent_formula_and_metrics=True,
                  incremental_gain_percent=float(100*(1-ratios.mean())),
                  cumulative_gain_percent=float(100*(1-old_ratios.mean())),
                  metric_gain_percent=dict(zip(KEYS, (100*(1-mean_ratios)).tolist())),
                  fold_gain_percent=dict(zip(map(str, ORIGINS), (100*(1-ratios.mean(axis=1))).tolist())),
                  metric_wins=int(sum(mean_ratios < 1-1e-8)), fold_wins=int(sum(ratios.mean(axis=1) < 1-1e-8)),
                  worst_single_deterioration_percent=float(max(0, 100*(ratios.max()-1))),
                  checks=checks, registration_sha256=sha(HERE/'registration.json'),
                  audit_sha256=sha(HERE/'audit_result.json'), verifier_sha256=sha(__file__),
                  blind=False, new_research_discovery=False, current_goal_met=False)
    if args.output:
        assert not args.output.exists(), args.output
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'checks'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
