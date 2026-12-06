"""Weekday Fourier + Multi-Transform Harmonic Anchor & Regime-Quantile Hybrid (Round 56)."""
import argparse
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round52_five_metric_bayes import R50

OUT = ROOT.parent / 'round56_cell30_fourier_regime_hybrid_20261104'
R54 = ROOT.parent / 'round54_cell30_ultra_high_gate_bayes_20261104'
R55 = ROOT.parent / 'round55_cell30_mae_rmse_regime_quantile_20261104'
CANDIDATES = ('fourier_regime_balanced', 'fourier_strong_tail', 'fourier_r54_bridge')


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r54 = read(R54 / 'frozen.json')
    r55 = read(R55 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R56 weekday Fourier harmonic anchor + regime-quantile hybrid for MAE/RMSE optimization',
        hypothesis=(
            'Foundation zero-shot models (Chronos, TimesFM, T0-gamma, Timestral) under-anchor cell-specific '
            'weekday diurnal amplitude when Sunday appears in early context, whereas per-cell 6-harmonic '
            'Fourier regressions in log1p and asinh spaces fitted strictly on weekday prefix rows (>=290 '
            'when available) capture cell-specific diurnal trajectories with zero cross-cell leakage. '
            'Combining the R55 regime-adaptive quantile-tree hybrid with causal weekday Fourier harmonic '
            'anchors should improve both MAE and RMSE while preserving percentage error stability.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r54_uh35_hashes={str(o): r54['prediction_hashes'][f'{o}/ultra_high_35'] for o in ORIGINS},
        r55_ath_hashes={str(o): r55['prediction_hashes'][f'{o}/adaptive_tree_hybrid'] for o in ORIGINS},
        r55_st_hashes={str(o): r55['prediction_hashes'][f'{o}/adaptive_strong_tail'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        fourier_harmonics=6,
        fourier_l2=0.01,
        weekday_prefix_rule='use rows [290:origin] when origin > 578 (at least 1 full weekday available), else [0:origin]',
        candidates=list(CANDIDATES),
        primary='fourier_regime_balanced',
        ablations=['fourier_strong_tail', 'fourier_r54_bridge'],
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use primary fourier_regime_balanced. '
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


def clock_basis(indices, harmonics=6):
    phase = np.asarray(indices, float) * 2.0 * np.pi / 288.0
    cols = [np.ones(len(phase), float)]
    for k in range(1, harmonics + 1):
        cols.append(np.sin(k * phase))
        cols.append(np.cos(k * phase))
    return np.column_stack(cols)


def causal_weekday_fourier(y_prefix, origin):
    prefix = np.asarray(y_prefix[:origin], float).copy()
    assert prefix.shape == (origin, 30) and np.isfinite(prefix).all()
    wk_start = 290 if origin > 578 else 0
    idx_tr = np.arange(wk_start, origin)
    idx_fu = np.arange(origin, origin + H)
    x_tr = clock_basis(idx_tr, 6)
    x_fu = clock_basis(idx_fu, 6)
    n_tr = len(idx_tr)
    reg = np.diag([0.0] + [0.01] * 12)
    gram = x_tr.T @ x_tr / n_tr + reg
    cap = 3.0 * prefix.max(0)

    coef_log = np.linalg.solve(gram, x_tr.T @ np.log1p(prefix[wk_start:origin]) / n_tr)
    p_log = np.expm1(np.clip(x_fu @ coef_log, 0.0, np.log1p(cap)))

    sc = np.maximum(prefix[wk_start:origin].mean(0), 1.0)
    coef_asinh = np.linalg.solve(gram, x_tr.T @ np.arcsinh(prefix[wk_start:origin] / sc) / n_tr)
    p_asinh = np.clip(np.maximum(np.sinh(x_fu @ coef_asinh) * sc, 0.0), 0.0, cap)

    assert p_log.shape == (H, 30) and np.isfinite(p_log).all() and (p_log >= 0).all()
    assert p_asinh.shape == (H, 30) and np.isfinite(p_asinh).all() and (p_asinh >= 0).all()
    return p_log, p_asinh, int(wk_start)


def build_candidates_for_origin(y_prefix, origin, r54_uh35, r55_ath, r55_st):
    p_log, p_asinh, wk_start = causal_weekday_fourier(y_prefix, origin)
    out = {
        'fourier_regime_balanced': 0.65 * r55_ath + 0.25 * p_log + 0.10 * p_asinh,
        'fourier_strong_tail': 0.65 * r55_st + 0.25 * p_log + 0.10 * p_asinh,
        'fourier_r54_bridge': 0.50 * r54_uh35 + 0.25 * r55_st + 0.25 * p_log,
    }
    for k, v in out.items():
        assert v.shape == (H, 30) and np.isfinite(v).all() and (v >= 0).all(), k
    return out, wk_start


def causal_select(origin, y_prefix, preds, base):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'fourier_regime_balanced', dict(reason='fixed_cold_start_primary', origins=[])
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
    chosen = min(eligible, key=lambda r: (r['mae_rmse_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'fourier_regime_balanced'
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

        p55_ath_path = R55 / f'predictions/{o}/adaptive_tree_hybrid.npy'
        assert sha(p55_ath_path) == plan['r55_ath_hashes'][str(o)]
        r55_ath = np.load(p55_ath_path)

        p55_st_path = R55 / f'predictions/{o}/adaptive_strong_tail.npy'
        assert sha(p55_st_path) == plan['r55_st_hashes'][str(o)]
        r55_st = np.load(p55_st_path)

        cand_map, wk_start = build_candidates_for_origin(y_prefix, o, r54_uh35, r55_ath, r55_st)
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
