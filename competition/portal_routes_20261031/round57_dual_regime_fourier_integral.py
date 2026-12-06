"""Dual-Regime Fourier-Quantile-Integral & State-Tree Hybrid for MAE/RMSE (Round 57)."""
import argparse
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round48_fit import load_quantiles
from round41_fit import at_quantile, integral
from round52_five_metric_bayes import R50
from round56_fourier_regime_hybrid import causal_weekday_fourier, R54

OUT = ROOT.parent / 'round57_cell30_dual_regime_fourier_integral_20261104'
CANDIDATES = ('dual_regime_600k', 'dual_regime_450k', 'high_regime_global')


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r50 = read(R50 / 'frozen.json')
    r54 = read(R54 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R57 dual-regime Fourier-quantile-integral & state-tree hybrid for MAE/RMSE optimization',
        hypothesis=(
            'R56 showed that weekday Fourier log-harmonic regression reduces MAE across all 3 forward windows '
            'while upper-quantile/integral foundation experts (timesfm_log_q55, timesfm_raw_int) and R50 mean '
            'state trees reduce high-flow RMSE. Combining a low-flow branch (0.60 R54_uh35 + 0.25 Fourier_log '
            '+ 0.15 R50_joint) with a high-flow branch (0.20 timesfm_raw_q50 + 0.20 timesfm_log_q55 + '
            '0.15 timesfm_raw_int + 0.15 t0gamma_log_q50 + 0.20 Fourier_log + 0.10 R50_mean) via a smooth '
            'predicted-flow gate g = ref / (ref + K) should simultaneously reduce MAE and RMSE while keeping '
            'percentage errors controlled.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r50_joint_hashes={str(o): r50['prediction_hashes'][f'{o}/joint'] for o in ORIGINS},
        r50_mean_hashes={str(o): r50['prediction_hashes'][f'{o}/mean'] for o in ORIGINS},
        r54_uh35_hashes={str(o): r54['prediction_hashes'][f'{o}/ultra_high_35'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        candidates=list(CANDIDATES),
        primary='dual_regime_600k',
        ablations=['dual_regime_450k', 'high_regime_global'],
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use primary dual_regime_600k. '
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


def build_candidates_for_origin(y_prefix, origin, expected_sha, ref, r54_uh35, r50_joint, r50_mean):
    p_four_log, _, wk_start = causal_weekday_fourier(y_prefix, origin)
    tq, tl = load_quantiles('timesfm', 'raw', origin, expected_sha)
    tlq, tll = load_quantiles('timesfm', 'log', origin, expected_sha)
    gq, gl = load_quantiles('t0gamma', 'log', origin, expected_sha)

    tf_raw_50 = at_quantile(tq, tl, 0.50)
    tf_raw_int = integral(tq, tl)
    tf_log_55 = at_quantile(tlq, tll, 0.55)
    t0_log_50 = at_quantile(gq, gl, 0.50)

    p_lo = 0.60 * r54_uh35 + 0.25 * p_four_log + 0.15 * r50_joint
    p_hi = (
        0.20 * tf_raw_50
        + 0.20 * tf_log_55
        + 0.15 * tf_raw_int
        + 0.15 * t0_log_50
        + 0.20 * p_four_log
        + 0.10 * r50_mean
    )
    g600 = ref / (ref + 6e5)
    g450 = ref / (ref + 4.5e5)

    out = {
        'dual_regime_600k': (1.0 - g600) * p_lo + g600 * p_hi,
        'dual_regime_450k': (1.0 - g450) * p_lo + g450 * p_hi,
        'high_regime_global': p_hi,
    }
    for k, v in out.items():
        assert v.shape == (H, 30) and np.isfinite(v).all() and (v >= 0).all(), k
    return out, wk_start


def causal_select(origin, y_prefix, preds, base):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'dual_regime_600k', dict(reason='fixed_cold_start_primary', origins=[])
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
    chosen = min(eligible, key=lambda r: (r['mae_rmse_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'dual_regime_600k'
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

        p54_path = R54 / f'predictions/{o}/ultra_high_35.npy'
        assert sha(p54_path) == plan['r54_uh35_hashes'][str(o)]
        r54_uh35 = np.load(p54_path)

        tree_j_path = R50 / f'predictions/{o}/joint.npy'
        assert sha(tree_j_path) == plan['r50_joint_hashes'][str(o)]
        r50_joint = np.load(tree_j_path)

        tree_m_path = R50 / f'predictions/{o}/mean.npy'
        assert sha(tree_m_path) == plan['r50_mean_hashes'][str(o)]
        r50_mean = np.load(tree_m_path)

        cand_map, wk_start = build_candidates_for_origin(
            y_prefix, o, plan['prefix_hashes'][str(o)], ref, r54_uh35, r50_joint, r50_mean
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
            weekday_start_index=wk_start,
            chosen=chosen,
            selection=sel_info,
        )
        write(folder / 'fit.json', rec)
        records.append(rec)
        print('FROZEN', o, chosen, f'wk_start={wk_start}', flush=True)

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
