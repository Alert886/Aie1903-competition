"""Regime-Adaptive Quantile & Tail-Tree Hybrid for MAE/RMSE Improvement (Round 55)."""
import argparse
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round48_fit import load_quantiles
from round41_fit import at_quantile
from round52_five_metric_bayes import R50, LEVELS

OUT = ROOT.parent / 'round55_cell30_mae_rmse_regime_quantile_20261104'
CANDIDATES = ('adaptive_tree_hybrid', 'adaptive_pure', 'adaptive_strong_tail')
DEC_WEIGHTS = {
    ('timesfm', 'raw'): 0.50,
    ('timesfm', 'log'): 0.20,
    ('t0gamma', 'log'): 0.15,
    ('timestral', 'log'): 0.15,
}


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r50 = read(R50 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R55 regime-adaptive quantile & tail-tree hybrid for MAE/RMSE optimization',
        hypothesis=(
            'R45_style_causal_rebuild blends chronos_raw_q45 and timesfm_raw_q45 equally, causing heavy '
            'under-prediction in the 300k-1M and >1M regimes, while R54 selected sub-median quantiles that '
            'favored percentage metrics over MAE/RMSE. Using a four-foundation decile distribution '
            '(0.50 timesfm_raw + 0.20 timesfm_log + 0.15 t0gamma_log + 0.15 timestral_log) with a smooth '
            'predicted-flow quantile schedule tau(ref) transitioning from 0.42 (<300k) to 0.50 (mid-flow) '
            'to 0.62–0.64 (>800k), plus causal R50 joint/mean state trees, should reduce MAE and RMSE by '
            '>=1.5% while keeping percentage metrics stable.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r50_joint_hashes={str(o): r50['prediction_hashes'][f'{o}/joint'] for o in ORIGINS},
        r50_mean_hashes={str(o): r50['prediction_hashes'][f'{o}/mean'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        decile_weights={f'{m}_{t}': w for (m, t), w in DEC_WEIGHTS.items()},
        candidates=list(CANDIDATES),
        primary='adaptive_tree_hybrid',
        ablations=['adaptive_pure', 'adaptive_strong_tail'],
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use primary adaptive_tree_hybrid. '
            'Once mature non-cold past origins exist (origins 1150, 1439), evaluate candidates on completed '
            'disjoint past blocks ending strictly before origin; pick lowest 0.5*(MAE_ratio + RMSE_ratio) '
            'among candidates with max relative metric ratio <= 1.02; otherwise fall back to primary.'
        ),
        target_mae_ratio=0.985,
        target_rmse_ratio=0.985,
        max_other_metric_ratio=1.02,
        no_current_or_future_labels=True,
        no_outer_hyperparameter_tuning=True,
        all_history_previously_exposed=True,
        chronological_weekday_validation=True,
        weekend_generalization_proven=False,
        official_scores_used_for_fit=False,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def load_four_model_deciles(origin, expected_sha):
    acc = np.zeros((9, H, 30), float)
    for (model, transform), weight in DEC_WEIGHTS.items():
        q, levels = load_quantiles(model, transform, origin, expected_sha)
        deciles = np.stack([at_quantile(q, levels, tau) for tau in LEVELS], axis=0)
        acc += weight * deciles
    return np.maximum.accumulate(acc, axis=0)


def eval_tau_schedule(deciles, tau_map):
    tau_clipped = np.clip(tau_map, LEVELS[0], LEVELS[-1])
    hi_idx = np.clip(np.searchsorted(LEVELS, tau_clipped), 1, len(LEVELS) - 1)
    lo_idx = hi_idx - 1
    w = (tau_clipped - LEVELS[lo_idx]) / (LEVELS[hi_idx] - LEVELS[lo_idx])
    p = np.take_along_axis(deciles, lo_idx[None], axis=0)[0] * (1.0 - w) + np.take_along_axis(deciles, hi_idx[None], axis=0)[0] * w
    assert p.shape == (H, 30) and np.isfinite(p).all() and (p >= 0).all()
    return p


def build_candidates_for_origin(origin, expected_sha, ref, r50_joint, r50_mean):
    deciles = load_four_model_deciles(origin, expected_sha)
    a = ref / (ref + 3e5)
    c = np.clip((ref - 8e5) / (ref + 1e6), 0.0, 1.0)

    tau_base = (1.0 - a) * 0.42 + a * ((1.0 - c) * 0.50 + c * 0.62)
    tau_strong = (1.0 - a) * 0.43 + a * ((1.0 - c) * 0.50 + c * 0.64)

    p_pure = eval_tau_schedule(deciles, tau_base)
    p_strong = eval_tau_schedule(deciles, tau_strong)

    out = {
        'adaptive_pure': p_pure,
        'adaptive_tree_hybrid': 0.85 * p_pure + 0.15 * r50_joint + 0.20 * c * (r50_mean - p_pure),
        'adaptive_strong_tail': 0.85 * p_strong + 0.15 * r50_joint + 0.20 * c * (r50_mean - p_strong),
    }
    for k, v in out.items():
        assert v.shape == (H, 30) and np.isfinite(v).all() and (v >= 0).all(), k
    return out, float(tau_base.mean())


def causal_select(origin, y_prefix, preds, base):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'adaptive_tree_hybrid', dict(reason='fixed_cold_start_primary', origins=[])
    truth = np.concatenate([y_prefix[s:s + H] for s in prior])
    b_score = metrics(truth, np.concatenate([base[s] for s in prior]))
    rows = []
    for name in CANDIDATES:
        v = metrics(truth, np.concatenate([preds[name][s] for s in prior]))
        ratios = v / b_score
        qualifies = bool(ratios[0] < 1.0 and ratios[1] < 1.0 and max(ratios[2:]) <= 1.02)
        rows.append(dict(
            candidate=name,
            mae_rmse_ratio=float(0.5 * (ratios[0] + ratios[1])),
            mean_ratio=float(ratios.mean()),
            qualifies=qualifies,
            ratios=ratios.tolist(),
        ))
    eligible = [r for r in rows if r['qualifies']]
    chosen = min(eligible, key=lambda r: (r['mae_rmse_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'adaptive_tree_hybrid'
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

        tree_m_path = R50 / f'predictions/{o}/mean.npy'
        assert sha(tree_m_path) == plan['r50_mean_hashes'][str(o)]
        r50_mean = np.load(tree_m_path)

        cand_map, mean_tau = build_candidates_for_origin(
            o, plan['prefix_hashes'][str(o)], ref, r50_joint, r50_mean
        )
        for name, val in cand_map.items():
            preds[name][o] = val

        chosen, sel_info = causal_select(o, y_prefix, preds, base)
        preds['causal_selected'][o] = preds[chosen][o].copy()

        folder = OUT / f'predictions/{o}'
        folder.mkdir(parents=True, exist_ok=True)
        for name in preds:
            p = preds[name][o]
            np.save(folder / f'{name}.npy', p)
            hashes[f'{o}/{name}'] = sha(folder / f'{name}.npy')

        rec = dict(
            origin=o,
            last_observed_index=o - 1,
            mean_scheduled_tau=mean_tau,
            chosen=chosen,
            selection=sel_info,
        )
        write(folder / 'fit.json', rec)
        records.append(rec)
        print('FROZEN', o, chosen, f'mean_tau={mean_tau:.4f}', flush=True)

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
        reaches_mae_rmse = bool(
            ratios[0] <= plan['target_mae_ratio']
            and ratios[1] <= plan['target_rmse_ratio']
            and max(ratios[2:]) <= plan['max_other_metric_ratio']
        )
        comparisons.append(dict(
            model=name,
            mae_reduction_pct=float(100.0 * (1.0 - ratios[0])),
            rmse_reduction_pct=float(100.0 * (1.0 - ratios[1])),
            mean_ratio=float(ratios.mean()),
            mean_error_reduction_pct=float(100.0 * (1.0 - ratios.mean())),
            improved_metrics=int((s < baseline).sum()),
            improved_metrics_by_fold=counts,
            max_other_metric_ratio=float(max(ratios[2:])),
            metric_ratios=dict(zip(METRICS, ratios.tolist())),
            absolute_deltas=dict(zip(METRICS, (s - baseline).tolist())),
            reaches_mae_rmse_target=reaches_mae_rmse,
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
