"""Ultra-high-flow gated Bayesian quantile decision + causal state-tree hybrid (Round 54)."""
import argparse
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round30_decisions import decision
from round52_five_metric_bayes import (
    R50,
    CAND_TAUS,
    SCENARIO_WEIGHTS,
    prefix_scales,
    five_metric_bayes_decision,
    load_composite_deciles,
)

OUT = ROOT.parent / 'round54_cell30_ultra_high_gate_bayes_20261104'
CANDIDATES = ('ultra_high_35', 'ultra_high_25', 'ultra_high_med_d2')


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r50 = read(R50 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R54 ultra-high-flow gated Bayesian quantile decision + causal state-tree hybrid',
        hypothesis=(
            'R53 showed that a smooth gate c = ref / (ref + 1e6) is still ~0.23-0.50 in the 300k-1M mid-flow '
            'band, pulling mid-flow predictions upward toward the 2-metric (MAE/RMSE) decision and eroding '
            'Masked>=300k at origin 861, while R52 without high-flow protection achieved mean_ratio=0.989142 '
            'but missed pooled MAE by +286. Replacing c with a hinge-activated ultra-high-flow gate '
            'c_hi = clip((ref - 8e5) / (ref + 1e6), 0, 1) keeps the 300k-800k mid-flow band completely '
            'unperturbed while lifting only ultra-high-flow predictions toward the 2-metric decision.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r50_joint_hashes={str(o): r50['prediction_hashes'][f'{o}/joint'] for o in ORIGINS},
        r50_median_hashes={str(o): r50['prediction_hashes'][f'{o}/median'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        scenario_weights={f'{m}_{t}': w for (m, t), w in SCENARIO_WEIGHTS.items()},
        rmse_surrogate_multiplier=2.0,
        ultra_high_gate='c_hi = clip((ref - 8e5) / (ref + 1e6), 0, 1), strictly zero for ref <= 800k',
        candidates=list(CANDIDATES),
        primary='ultra_high_35',
        ablations=['ultra_high_25', 'ultra_high_med_d2'],
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use primary ultra_high_35. '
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


def build_candidates_for_origin(y_prefix, origin, expected_sha, ref, r50_joint, r50_median):
    scales = prefix_scales(y_prefix, origin)
    deciles = load_composite_deciles(origin, expected_sha)
    p_b, best_idx = five_metric_bayes_decision(deciles, scales, 2.0)
    two_scales = np.array([scales['s_mae'], scales['s_rmse']])
    d2_50 = decision(deciles, two_scales, 0.50)

    p_low = 0.70 * p_b + 0.30 * r50_joint
    c_hi = np.clip((ref - 8e5) / (ref + 1e6), 0.0, 1.0)
    out = {
        'ultra_high_35': p_low + 0.35 * c_hi * (d2_50 - p_low),
        'ultra_high_25': p_low + 0.25 * c_hi * (d2_50 - p_low),
        'ultra_high_med_d2': p_low + 0.20 * c_hi * (r50_median - p_low) + 0.20 * c_hi * (d2_50 - p_low),
    }
    for k, v in out.items():
        assert v.shape == (H, 30) and np.isfinite(v).all() and (v >= 0).all(), k
    return out, scales, best_idx


def causal_select(origin, y_prefix, preds, base):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'ultra_high_35', dict(reason='fixed_cold_start_primary', origins=[])
    truth = np.concatenate([y_prefix[s:s + H] for s in prior])
    b_score = metrics(truth, np.concatenate([base[s] for s in prior]))
    rows = []
    for name in CANDIDATES:
        v = metrics(truth, np.concatenate([preds[name][s] for s in prior]))
        counts = [int((metrics(y_prefix[s:s + H], preds[name][s]) < metrics(y_prefix[s:s + H], base[s])).sum()) for s in prior]
        qualifies = bool((v < b_score).sum() >= 4 and sum(c >= 4 for c in counts) > len(counts) / 2 and max(v / b_score) <= 1.02)
        rows.append(dict(candidate=name, mean_ratio=float((v / b_score).mean()), qualifies=qualifies, metrics=v.tolist(), blocks=counts))
    eligible = [r for r in rows if r['qualifies']]
    chosen = min(eligible, key=lambda r: (r['mean_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'ultra_high_35'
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

        tree_j_path = R50 / f'predictions/{o}/joint.npy'
        assert sha(tree_j_path) == plan['r50_joint_hashes'][str(o)]
        r50_joint = np.load(tree_j_path)

        tree_m_path = R50 / f'predictions/{o}/median.npy'
        assert sha(tree_m_path) == plan['r50_median_hashes'][str(o)]
        r50_median = np.load(tree_m_path)

        cand_map, scales, best_idx = build_candidates_for_origin(
            y_prefix, o, plan['prefix_hashes'][str(o)], ref, r50_joint, r50_median
        )
        for name, val in cand_map.items():
            preds[name][o] = val

        chosen, sel_info = causal_select(o, y_prefix, preds, base)
        preds['causal_selected'][o] = preds[chosen][o].copy()

        folder = OUT / f'predictions/{o}'
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / 'best_quantile_index.npy', best_idx)
        for name in preds:
            p = preds[name][o]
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
        print('FROZEN', o, chosen, flush=True)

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
