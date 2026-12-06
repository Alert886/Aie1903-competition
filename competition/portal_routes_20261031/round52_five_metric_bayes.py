"""Five-metric Bayesian quantile decision + causal state-tree hybrid (Round 52)."""
import argparse
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round48_fit import load_quantiles
from round41_fit import at_quantile

OUT = ROOT.parent / 'round52_cell30_five_metric_bayes_20261104'
R50 = ROOT.parent / 'round50_cell30_state_trees_20261104'
CANDIDATES = ('hybrid_bayes_tree', 'pure_bayes', 'anchored_bayes')
LEVELS = np.arange(1, 10) / 10
CAND_TAUS = np.linspace(0.1, 0.9, 81)
SCENARIO_WEIGHTS = {
    ('timesfm', 'raw'): 0.40,
    ('timesfm', 'log'): 0.30,
    ('t0gamma', 'log'): 0.30,
}


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r50 = read(R50 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R52 five-metric Bayesian quantile decision + causal state-tree hybrid',
        hypothesis=(
            'R45_style_causal_rebuild anchors on a 2-metric (MAE/RMSE) quantile decision from single timesfm_log '
            'and a 50/50 chronos/timesfm q45 blend. Replacing the decision core with an analytical 5-metric '
            'Bayesian decision over calibrated multi-foundation deciles (0.40 timesfm_raw + 0.30 timesfm_log + '
            '0.30 t0gamma_log), using only prefix-derived seasonal scales and threshold prevalence, and combining '
            'with the causal R50 joint state-tree forecast, should improve all five metrics across forward windows.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r50_joint_hashes={str(o): r50['prediction_hashes'][f'{o}/joint'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        scenario_weights={f'{m}_{t}': w for (m, t), w in SCENARIO_WEIGHTS.items()},
        rmse_surrogate_multiplier=2.0,
        candidate_grid='81 linearly spaced quantiles in [0.10, 0.90]',
        candidates=list(CANDIDATES),
        primary='hybrid_bayes_tree',
        ablations=['pure_bayes', 'anchored_bayes'],
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use primary hybrid_bayes_tree. '
            'Once mature non-cold past origins exist (origins 1150, 1439), evaluate candidates on completed '
            'disjoint past blocks ending strictly before origin; pick lowest mean_ratio among candidates with '
            '>=4 improved pooled metrics, >=4 improved metrics on majority of blocks, and max ratio <= 1.02; '
            'otherwise fall back to primary.'
        ),
        target_mean_ratio=0.99,
        min_improved_metrics=4,
        min_four_metric_winning_blocks=2,
        max_single_metric_ratio=1.02,
        no_current_or_future_labels=True,
        no_outer_hyperparameter_tuning=True,
        all_history_previously_exposed=True,
        chronological_weekday_validation=True,
        weekend_generalization_proven=False,
        official_scores_used_for_fit=False,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def prefix_scales(y_prefix, origin):
    prefix = np.asarray(y_prefix[:origin], float).copy()
    assert prefix.shape == (origin, 30) and np.isfinite(prefix).all()
    assert origin > 288
    s_naive = metrics(prefix[288:origin], prefix[:origin - 288])
    s_mae = max(float(s_naive[0]), 1.0)
    s_rmse = max(float(s_naive[1]), 1.0)
    s_mape = max(float(s_naive[2]) / 100.0, 1e-6)
    s_m30 = max(float(s_naive[3]) / 100.0, 1e-6)
    s_m100 = max(float(s_naive[4]) / 100.0, 1e-6)
    p30 = max(float((prefix >= 3e5).mean()), 0.05)
    p100 = max(float((prefix >= 1e6).mean()), 0.05)
    return dict(s_mae=s_mae, s_rmse=s_rmse, s_mape=s_mape, s_m30=s_m30, s_m100=s_m100, p30=p30, p100=p100)


def five_metric_bayes_decision(decile_scenarios, scales, rmse_mult=2.0):
    samples = np.maximum(np.asarray(decile_scenarios, float), 1.0)
    assert samples.shape == (9, H, 30) and np.isfinite(samples).all()
    assert (np.diff(samples, axis=0) >= -1e-6).all()
    samples = np.maximum.accumulate(samples, axis=0)
    cands = np.stack([at_quantile(samples, LEVELS, tau) for tau in CAND_TAUS], axis=0)
    w_l1 = (
        1.0 / scales['s_mae']
        + 1.0 / (samples * scales['s_mape'])
        + (samples >= 3e5) / (scales['p30'] * samples * scales['s_m30'])
        + (samples >= 1e6) / (scales['p100'] * samples * scales['s_m100'])
    ) / 9.0
    diff = cands[:, None, :, :] - samples[None, :, :, :]
    risk = (np.abs(diff) * w_l1[None, :, :, :]).sum(axis=1) + rmse_mult * 0.5 * (diff ** 2).mean(axis=1) / (scales['s_rmse'] ** 2)
    best_idx = np.argmin(risk, axis=0)
    pred = np.take_along_axis(cands, best_idx[None, :, :], axis=0)[0]
    assert pred.shape == (H, 30) and np.isfinite(pred).all() and (pred >= 0).all()
    return pred, best_idx


def load_composite_deciles(origin, expected_sha):
    acc = np.zeros((9, H, 30), float)
    for (model, transform), weight in SCENARIO_WEIGHTS.items():
        q, levels = load_quantiles(model, transform, origin, expected_sha)
        deciles = np.stack([at_quantile(q, levels, tau) for tau in LEVELS], axis=0)
        acc += weight * deciles
    return np.maximum.accumulate(acc, axis=0)


def causal_select(origin, y_prefix, preds, base):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'hybrid_bayes_tree', dict(reason='fixed_cold_start_primary', origins=[])
    truth = np.concatenate([y_prefix[s:s + H] for s in prior])
    b_score = metrics(truth, np.concatenate([base[s] for s in prior]))
    rows = []
    for name in CANDIDATES:
        v = metrics(truth, np.concatenate([preds[name][s] for s in prior]))
        counts = [int((metrics(y_prefix[s:s + H], preds[name][s]) < metrics(y_prefix[s:s + H], base[s])).sum()) for s in prior]
        qualifies = bool((v < b_score).sum() >= 4 and sum(c >= 4 for c in counts) > len(counts) / 2 and max(v / b_score) <= 1.02)
        rows.append(dict(candidate=name, mean_ratio=float((v / b_score).mean()), qualifies=qualifies, metrics=v.tolist(), blocks=counts))
    eligible = [r for r in rows if r['qualifies']]
    chosen = min(eligible, key=lambda r: (r['mean_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'hybrid_bayes_tree'
    return chosen, dict(origins=prior, last_label=max(prior) + H - 1, candidates=rows)


def fit():
    assert not (OUT / 'frozen.json').exists(), 'Already frozen.'
    plan = read(OUT / 'plan.json')
    preds = {k: {} for k in (*CANDIDATES, 'causal_selected')}
    base = {}
    records = []
    hashes = {}
    for o in ORIGINS:
        prefix_path = R48 / f'prefix_{o}.csv'
        assert sha(prefix_path) == plan['prefix_hashes'][str(o)]
        y_prefix = pd.read_csv(prefix_path).iloc[:, 1:].to_numpy(float)
        assert y_prefix.shape == (o, 30)

        ref_path = R48 / f'predictions/{o}/R45_style_causal_rebuild.npy'
        assert sha(ref_path) == plan['reference_hashes'][str(o)]
        ref = np.load(ref_path)
        base[o] = ref

        tree_path = R50 / f'predictions/{o}/joint.npy'
        assert sha(tree_path) == plan['r50_joint_hashes'][str(o)]
        r50_joint = np.load(tree_path)

        scales = prefix_scales(y_prefix, o)
        deciles = load_composite_deciles(o, plan['prefix_hashes'][str(o)])
        p_bayes, best_idx = five_metric_bayes_decision(deciles, scales, plan['rmse_surrogate_multiplier'])

        preds['pure_bayes'][o] = p_bayes
        preds['anchored_bayes'][o] = 0.75 * p_bayes + 0.25 * ref
        preds['hybrid_bayes_tree'][o] = 0.75 * p_bayes + 0.25 * r50_joint

        chosen, sel_info = causal_select(o, y_prefix, preds, base)
        preds['causal_selected'][o] = preds[chosen][o].copy()

        folder = OUT / f'predictions/{o}'
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / 'best_quantile_index.npy', best_idx)
        for name in preds:
            p = preds[name][o]
            assert p.shape == (H, 30) and np.isfinite(p).all() and (p >= 0).all()
            np.save(folder / f'{name}.npy', p)
            hashes[f'{o}/{name}'] = sha(folder / f'{name}.npy')

        rec = dict(
            origin=o,
            last_observed_index=o - 1,
            scales=scales,
            mean_selected_quantile=float(CAND_TAUS[best_idx].mean()),
            chosen=chosen,
            selection=sel_info,
        )
        write(folder / 'fit.json', rec)
        records.append(rec)
        print('FROZEN', o, chosen, f"mean_q={rec['mean_selected_quantile']:.4f}", flush=True)

    write(OUT / 'frozen.json', dict(
        records=records,
        prediction_hashes=hashes,
        primary=plan['primary'],
        outer_scores_read=False,
        automatic_submission=False,
    ))


def score():
    assert not (OUT / 'evaluation.json').exists(), 'Already evaluated.'
    plan = read(OUT / 'plan.json')
    frozen = read(OUT / 'frozen.json')
    frame = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    y = frame.iloc[:, 1:].to_numpy(float)
    truth = np.concatenate([y[o:o + H] for o in OUTER])
    dates = pd.to_datetime(pd.concat([frame.iloc[o:o + H, 0] for o in OUTER]))
    ref = {o: np.load(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in OUTER}
    baseline = metrics(truth, np.concatenate([ref[o] for o in OUTER]))

    names = ['R45_style_causal_rebuild', *CANDIDATES, 'causal_selected']
    rows = []
    blocks = []
    clocks = []
    comparisons = []
    for name in names:
        ps = {}
        for o in OUTER:
            if name == 'R45_style_causal_rebuild':
                ps[o] = ref[o]
            else:
                path = OUT / f'predictions/{o}/{name}.npy'
                assert sha(path) == frozen['prediction_hashes'][f'{o}/{name}']
                ps[o] = np.load(path)
        pred = np.concatenate([ps[o] for o in OUTER])
        s = metrics(truth, pred)
        rows.append(dict(model=name, **dict(zip(METRICS, s))))
        counts = []
        for o in OUTER:
            sv = metrics(y[o:o + H], ps[o])
            bv = metrics(y[o:o + H], ref[o])
            counts.append(int((sv < bv).sum()))
            blocks.append(dict(model=name, origin=o, **dict(zip(METRICS, sv))))
        for label, lo, hi in [('00_06', 0, 6), ('06_12', 6, 12), ('12_18', 12, 18), ('18_24', 18, 24)]:
            m = np.asarray((dates.dt.hour >= lo) & (dates.dt.hour < hi))
            clocks.append(dict(model=name, clock=label, **dict(zip(METRICS, metrics(truth[m], pred[m])))))
        ratios = s / baseline
        qualifies = bool(
            (s < baseline).sum() >= plan['min_improved_metrics']
            and sum(c >= 4 for c in counts) >= plan['min_four_metric_winning_blocks']
            and max(ratios) <= plan['max_single_metric_ratio']
        )
        comparisons.append(dict(
            model=name,
            mean_ratio=float(ratios.mean()),
            mean_error_reduction_pct=float(100.0 * (1.0 - ratios.mean())),
            improved_metrics=int((s < baseline).sum()),
            improved_metrics_by_fold=counts,
            max_single_metric_ratio=float(max(ratios)),
            metric_ratios=dict(zip(METRICS, ratios.tolist())),
            absolute_deltas=dict(zip(METRICS, (s - baseline).tolist())),
            qualifies=qualifies,
            reaches_target=bool(qualifies and ratios.mean() <= plan['target_mean_ratio']),
        ))

    pd.DataFrame(rows).to_csv(OUT / 'pooled_metrics.csv', index=False)
    pd.DataFrame(blocks).to_csv(OUT / 'fold_metrics.csv', index=False)
    pd.DataFrame(clocks).to_csv(OUT / 'clock_metrics.csv', index=False)
    primary = next(r for r in comparisons if r['model'] == plan['primary'])
    selected = next(r for r in comparisons if r['model'] == 'causal_selected')
    write(OUT / 'evaluation.json', dict(
        pooled=rows,
        folds=blocks,
        clocks=clocks,
        comparisons=comparisons,
        primary=primary,
        causal_selected=selected,
        recipe_fixed_before_outer_scoring=True,
        chronological=True,
        reference_is_rebuilt_method_not_official_weights=True,
        all_history_previously_exposed=True,
        weekend_generalization_proven=False,
        automatic_submission=False,
    ))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(comparisons).drop(columns=['metric_ratios', 'absolute_deltas']).to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['plan', 'fit', 'score'])
    a = p.parse_args()
    {'plan': register, 'fit': fit, 'score': score}[a.stage]()
