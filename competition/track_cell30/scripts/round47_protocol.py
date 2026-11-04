"""Nested Sunday blocks: value isolation at BOTH model fitting and calibration selection."""
from itertools import combinations
import numpy as np
import pandas as pd
from round46_holdout import FOLDS, SEEDS, CONTEXT, H, TRAIN_END, INFER

PAIRS = list(combinations(range(4), 2))
FAMILIES = ('flow', 'flow_clock', 'flow_experts')
STRENGTHS = (.5, 1.)
CAP = .15
RIDGE = .03


def prepare(values, dates, excluded):
    values = np.asarray(values, dtype=float).copy()
    assert values.shape == (TRAIN_END, 30)
    for fold in excluded:
        lo, hi = FOLDS[fold]; values[lo:hi] = np.nan
    observed = np.isfinite(values).all(1)
    assert (~observed).sum() == 72 * len(excluded)
    dates = pd.DatetimeIndex(dates)
    weekdays = np.asarray(dates[:TRAIN_END].dayofweek < 5)
    assert observed[weekdays].all()
    scale = np.maximum(values[weekdays].mean(0), 1.)
    global_scale = max(float(values[weekdays].mean()), 1.)
    minute = np.asarray(dates[:TRAIN_END].hour * 60 + dates[:TRAIN_END].minute)
    bridge = np.stack([values[weekdays & (minute == m)].mean(0) for m in (1430, 1435)])
    prefix = np.concatenate([values, bridge])
    assert np.isfinite(prefix[-CONTEXT:]).all()
    cumulative = np.r_[0, np.cumsum(~observed)]
    starts = np.arange(CONTEXT, TRAIN_END)
    valid = np.zeros(TRAIN_END, bool)
    valid[starts] = cumulative[starts] == cumulative[starts - CONTEXT]
    leads = np.full((TRAIN_END, H), -1, np.int16)
    counts = np.zeros(TRAIN_END, int)
    for target in np.flatnonzero(observed):
        options = np.arange(min(H - 1, target - CONTEXT) + 1)
        options = options[valid[target - options]]
        leads[target, :len(options)] = options; counts[target] = len(options)
    targets, slots = np.where(leads >= 0); start = targets - leads[targets, slots]
    for fold in excluded:
        lo, hi = FOLDS[fold]
        assert not ((targets >= lo) & (targets < hi)).any()
        assert not ((start > lo) & (start - CONTEXT < hi)).any()
    return dict(prefix=prefix, observed=observed, weekdays=weekdays, scale=scale,
                global_scale=global_scale, leads=leads, counts=counts,
                eligible_pairs=int(len(targets)), bridge=bridge)


def main():
    from round33_protocol import ROOT, read, write, sha
    out = ROOT.parent / 'round47_cell30_nested_residual_20261104'
    assert not (out / 'plan.json').exists(), 'Protocol already frozen.'
    r46 = ROOT.parent / 'round46_cell30_sunday_block_holdout_20261104'
    old = read(r46 / 'plan.json')
    assert (r46 / 'gpu/complete.json').exists()
    out.mkdir(exist_ok=True)
    records = []
    dates = None
    for pair in PAIRS:
        # Start from one already sanitized outer fold, then remove the inner fold.
        table = pd.read_csv(r46 / f'fold{pair[0]}_train_SANITIZED.csv')
        values = table.iloc[:, 1:].to_numpy(float)
        dates = pd.date_range(pd.to_datetime(table.iloc[0, 0]), periods=INFER + H, freq='5min')
        state = prepare(values, dates, pair)
        changed = values.copy()
        for f in pair:
            lo, hi = FOLDS[f]; changed[lo:hi] = 1e12
        mutated = prepare(changed, dates, pair)
        for key in state: np.testing.assert_equal(state[key], mutated[key])
        clean = pd.DataFrame(state['prefix'][:TRAIN_END], columns=table.columns[1:])
        clean.insert(0, table.columns[0], table.iloc[:, 0])
        tag = f'f{pair[0]}_{pair[1]}'; path = out / f'{tag}_SANITIZED.csv'
        clean.to_csv(path, index=False)
        records.append(dict(pair=list(pair), tag=tag, sha256=sha(path), eligible_pairs=state['eligible_pairs']))
    write(out / 'plan.json', dict(
        experiment='R47 nested blocked calibration on R45; all outer folds scored once after freezing',
        pairs=records, seeds=list(SEEDS), base_steps=2000, head_steps=500,
        primary_backbone=old['backbones'][0], backbones=old['backbones'],
        expert_names=old['expert_names'], backbone_prediction_hashes=old['backbone_prediction_hashes'],
        outer_models='R46 fresh single-block-excluded R45 models, unchanged',
        inner_models='fresh R45 models excluding BOTH outer and inner blocks, including inputs/scalers/targets',
        families=list(FAMILIES), strengths=list(STRENGTHS), correction_cap=CAP, ridge=RIDGE,
        features='only prediction values, clean expert forecasts and known sin/cos clock; no true-flow routing',
        fitting='mean of five metric ratios relative to training R45 + coefficient ridge; L-BFGS-B; shared 3/9/6 coefficients; no cell/time lookup tables',
        selection='pool the three inner holdouts; require >=4 improved metrics, >=2/3 blocks with >=4 improvements, remaining ratio<=1.02; minimum mean metric ratio, then smaller model and strength; otherwise identity',
        outer_acceptance='>=4 pooled improvements AND >=3/4 blocks with >=4 improvements; remaining ratio<=1.02',
        no_outer_scores_used_for_selection=True, additional_outer_tuning_forbidden=True,
        retrospective_clock_transfer=True, historically_exposed_Sunday=True, independent_forward_validation=False,
        automatic_submission=False))
    print('FROZEN', out, 'pairs', len(records))


if __name__ == '__main__': main()
