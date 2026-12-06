"""Strict Sunday value holdout; retrospective clock transfer, NOT forward validation."""
from pathlib import Path
import numpy as np
import pandas as pd

FOLDS = [(2 + 72 * i, 2 + 72 * (i + 1)) for i in range(4)]
SEEDS = (42, 1903, 2026, 1103, 3407)
CONTEXT, H, TRAIN_END, INFER = 48, 289, 1728, 1730


def sanitize(values, fold):
    out = np.asarray(values, dtype=float).copy()
    assert out.shape == (TRAIN_END, 30)
    lo, hi = FOLDS[fold]
    out[lo:hi] = np.nan
    assert np.isnan(out).all(1).sum() == 72
    assert np.isfinite(out[np.arange(TRAIN_END) < lo]).all()
    assert np.isfinite(out[hi:]).all()
    return out


def prepare(values, dates, fold):
    values = sanitize(values, fold)
    dates = pd.DatetimeIndex(dates)
    observed = np.isfinite(values).all(1)
    weekdays = np.asarray(dates[:TRAIN_END].dayofweek < 5)
    assert observed[weekdays].all()
    scale = np.maximum(values[weekdays].mean(0), 1.)
    global_scale = max(float(values[weekdays].mean()), 1.)
    minute = np.asarray(dates[:TRAIN_END].hour * 60 + dates[:TRAIN_END].minute)
    bridge = np.stack([values[weekdays & (minute == m)].mean(0) for m in (1430, 1435)])
    prefix = np.concatenate([values, bridge])
    assert np.isfinite(prefix[-CONTEXT:]).all()
    missing_cumsum = np.r_[0, np.cumsum(~observed)]
    starts = np.arange(CONTEXT, TRAIN_END)
    valid_start = np.zeros(TRAIN_END, dtype=bool)
    valid_start[starts] = missing_cumsum[starts] == missing_cumsum[starts - CONTEXT]
    leads = np.full((TRAIN_END, H), -1, dtype=np.int16)
    counts = np.zeros(TRAIN_END, dtype=int)
    for target in np.flatnonzero(observed):
        options = np.arange(min(H - 1, target - CONTEXT) + 1)
        if not len(options):
            continue
        options = options[valid_start[target - options]]
        leads[target, :len(options)] = options
        counts[target] = len(options)
    # Exhaustive proof over all eligible (target, lead) combinations, not sampled checks.
    target, slot = np.where(leads >= 0)
    start = target - leads[target, slot]
    lo, hi = FOLDS[fold]
    assert not ((target >= lo) & (target < hi)).any()
    assert not ((start > lo) & (start - CONTEXT < hi)).any()
    assert (target < TRAIN_END).all() and (start >= CONTEXT).all()
    assert np.isfinite(scale).all()
    return dict(prefix=prefix, observed=observed, weekdays=weekdays, scale=scale,
                global_scale=global_scale, leads=leads, counts=counts,
                eligible_pairs=int(len(target)), bridge=bridge)


def prepare_local():
    from round33_protocol import ROOT, read, write, sha
    out = ROOT.parent / 'round46_cell30_sunday_block_holdout_20261104'
    assert not (out / 'plan.json').exists(), 'Preserve frozen protocol.'
    r41 = ROOT.parent / 'round41_cell30_sunday_holdout_20261103'
    manifest = read(r41 / 'frozen/manifest.json')
    assert manifest['sunday_labels_used'] is False
    assert manifest['official_scores_used'] is False
    table = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    dates = pd.date_range(pd.to_datetime(table.iloc[0, 0]), periods=INFER + H, freq='5min')
    x = table.iloc[:, 1:].to_numpy(float)
    assert list(pd.DatetimeIndex(table.iloc[2:290, 0]).dayofweek.unique()) == [6]
    out.mkdir(exist_ok=True)
    records = []
    for fold, (lo, hi) in enumerate(FOLDS):
        clean = sanitize(x, fold)
        changed = x.copy(); changed[lo:hi] = 1e12
        a, b = prepare(x, dates, fold), prepare(changed, dates, fold)
        for key in a:
            np.testing.assert_equal(a[key], b[key])
        frame = pd.DataFrame(clean, columns=table.columns[1:])
        frame.insert(0, table.columns[0], table.iloc[:, 0])
        path = out / f'fold{fold}_train_SANITIZED.csv'
        frame.to_csv(path, index=False)
        records.append(dict(fold=fold, rows=[lo, hi], time=[str(dates[lo]), str(dates[hi-1])],
                            eligible_pairs=a['eligible_pairs'], heldout_mutation_invariant=True,
                            sanitized_sha256=sha(path)))
    table.iloc[2:290].to_csv(out / 'sunday_labels_LOCAL_ONLY.csv', index=False)
    paths = {}
    for name in set(manifest['expert_names'] + ['R36_style_weekday_refit', 'timestral_raw_median']):
        path = r41 / f'frozen/{name}/prediction_1440.npy'
        p = np.load(path)
        assert p.shape == (289, 30) and np.isfinite(p).all() and (p >= 0).all()
        paths[name] = sha(path)
    write(out / 'plan.json', dict(
        experiment='R46 blocked Sunday value holdout with retrospective clock transfer',
        folds=records, seeds=list(SEEDS), base_steps=2000, head_steps=500,
        training_end=TRAIN_END, inference_origin=INFER, context=CONTEXT, horizon=H,
        backbones=['R36_style_weekday_refit', 'timestral_raw_median'], expert_names=manifest['expert_names'],
        backbone_prediction_hashes=paths, methods=['backbone', 'R44_method', 'R45_method', 'R46_consensus_retraction'],
        new_method='base + 0.5*(R44-base) + 1.25*(R45-R44); fixed before scores; no outer selection of weights',
        scale_fit='only real weekday values; heldout excluded; bridge never a training target',
        sampling='eligible observed target; valid lead whose entire 48-row input avoids heldout; uniform cell',
        training='fresh weekday-target base per fold/seed; paired equal/4x-weekend heads; encoder frozen',
        inference='last Friday 48 inputs; last two slots bridged from Mon-Thu same-clock means; align first288 forecasts to Sunday clock',
        comparison_scope='R44/R45 mechanisms on clean rebuilt weekday-only backbones; NOT original submitted models',
        training_after_validation_date=True, historically_exposed_sunday=True,
        independent_forward_validation=False, original_submission_weights_reused=False,
        heldout_labels_uploaded=False, automatic_submission=False))
    print('PREPARED', out)
    print(records)


if __name__ == '__main__':
    prepare_local()
