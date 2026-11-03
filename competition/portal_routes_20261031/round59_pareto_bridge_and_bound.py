"""Pareto Bridge Ensemble & Optimistic Simplex Capacity Diagnostic (Round 59)."""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round48_fit import load_quantiles
from round41_fit import at_quantile, integral
from round49_constrained import load_pool
from round50_state_trees import OUT as R50
from round56_fourier_regime_hybrid import causal_weekday_fourier, R54

OUT = ROOT.parent / 'round59_cell30_pareto_bridge_and_bound_20261104'
R56 = ROOT.parent / 'round56_cell30_fourier_regime_hybrid_20261104'
R57 = ROOT.parent / 'round57_cell30_dual_regime_fourier_integral_20261104'
R58 = ROOT.parent / 'round58_cell30_consensus_tail_booster_20261104'
CANDIDATES = ('pareto_bridge_50_50', 'pareto_tri_40_30_30', 'pareto_r54_r56_r57')


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r54 = read(R54 / 'frozen.json')
    r56 = read(R56 / 'frozen.json')
    r57 = read(R57 / 'frozen.json')
    r58 = read(R58 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R59 Pareto bridge ensemble & optimistic simplex capacity diagnostic',
        hypothesis=(
            'R56 fourier_r54_bridge improved all 5 pooled metrics simultaneously, while R57 dual_regime_600k '
            'and R58 consensus_trim7_tail45 pushed RMSE and MAE further at a small percentage-error cost. '
            'Combining these complementary causal branches should achieve simultaneous 5-metric or 4-metric '
            'improvements with stronger MAE+RMSE gains, while an explicitly labeled post-hoc simplex capacity '
            'diagnostic quantifies the mathematical upper bound of the frozen 19-expert pool on the 3 forward windows.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r54_uh35_hashes={str(o): r54['prediction_hashes'][f'{o}/ultra_high_35'] for o in ORIGINS},
        r56_bridge_hashes={str(o): r56['prediction_hashes'][f'{o}/fourier_r54_bridge'] for o in ORIGINS},
        r57_dual600_hashes={str(o): r57['prediction_hashes'][f'{o}/dual_regime_600k'] for o in ORIGINS},
        r58_trim7_hashes={str(o): r58['prediction_hashes'][f'{o}/consensus_trim7_tail45'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        candidates=list(CANDIDATES),
        primary='pareto_bridge_50_50',
        ablations=['pareto_tri_40_30_30', 'pareto_r54_r56_r57'],
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use primary pareto_bridge_50_50. '
            'Once mature non-cold past origins exist (origins 1150, 1439), evaluate candidates on completed '
            'disjoint past blocks ending strictly before origin; pick lowest 0.5*(MAE_ratio + RMSE_ratio) '
            'among candidates with >=4 improved metrics and max relative metric ratio <= 1.005; '
            'otherwise fall back to primary.'
        ),
        target_mae_ratio=0.985,
        target_rmse_ratio=0.985,
        max_other_metric_ratio=1.005,
        no_current_or_future_labels=True,
        no_outer_hyperparameter_tuning=True,
        all_history_previously_exposed=True,
        chronological_weekday_validation=True,
        weekend_generalization_proven=False,
        official_scores_used_for_fit=False,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def build_candidates_for_origin(r54_uh35, r56_bridge, r57_dual600, r58_trim7):
    out = {
        'pareto_bridge_50_50': 0.50 * r56_bridge + 0.50 * r58_trim7,
        'pareto_tri_40_30_30': 0.40 * r56_bridge + 0.30 * r57_dual600 + 0.30 * r58_trim7,
        'pareto_r54_r56_r57': 0.40 * r54_uh35 + 0.30 * r56_bridge + 0.30 * r57_dual600,
    }
    for k, v in out.items():
        assert v.shape == (H, 30) and np.isfinite(v).all() and (v >= 0).all(), k
    return out


def causal_select(origin, y_prefix, preds, base):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'pareto_bridge_50_50', dict(reason='fixed_cold_start_primary', origins=[])
    truth = np.concatenate([y_prefix[s:s + H] for s in prior])
    b_score = metrics(truth, np.concatenate([base[s] for s in prior]))
    rows = []
    for name in CANDIDATES:
        v = metrics(truth, np.concatenate([preds[name][s] for s in prior]))
        ratios = v / b_score
        qualifies = bool((v < b_score).sum() >= 4 and max(ratios) <= 1.005)
        rows.append(dict(
            candidate=name,
            mae_rmse_ratio=float(0.5 * (ratios[0] + ratios[1])),
            mean_ratio=float(ratios.mean()),
            improved_metrics=int((v < b_score).sum()),
            qualifies=qualifies,
            ratios=ratios.tolist(),
        ))
    eligible = [r for r in rows if r['qualifies']]
    chosen = min(eligible, key=lambda r: (r['mae_rmse_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'pareto_bridge_50_50'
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

        p54 = np.load(R54 / f'predictions/{o}/ultra_high_35.npy')
        assert sha(R54 / f'predictions/{o}/ultra_high_35.npy') == plan['r54_uh35_hashes'][str(o)]
        p56 = np.load(R56 / f'predictions/{o}/fourier_r54_bridge.npy')
        assert sha(R56 / f'predictions/{o}/fourier_r54_bridge.npy') == plan['r56_bridge_hashes'][str(o)]
        p57 = np.load(R57 / f'predictions/{o}/dual_regime_600k.npy')
        assert sha(R57 / f'predictions/{o}/dual_regime_600k.npy') == plan['r57_dual600_hashes'][str(o)]
        p58 = np.load(R58 / f'predictions/{o}/consensus_trim7_tail45.npy')
        assert sha(R58 / f'predictions/{o}/consensus_trim7_tail45.npy') == plan['r58_trim7_hashes'][str(o)]

        cand_map = build_candidates_for_origin(p54, p56, p57, p58)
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

        rec = dict(origin=o, last_observed_index=o - 1, chosen=chosen, selection=sel_info)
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

    # Post-hoc optimistic simplex capacity diagnostic on outer 3 windows (explicitly marked diagnostic_only=True, promotable=False):
    plan48 = read(R48 / 'plan.json')
    plan49 = read(R48.parent / 'round49_cell30_constrained_mixture_20261104/plan.json')
    prefix, base_all, pool = load_pool(plan49)
    cands19 = {}
    for item in plan48['origins']:
        o = item['origin']
        if o not in OUTER:
            continue
        sha_o = item['sha256']
        tq, tl = load_quantiles('timesfm', 'raw', o, sha_o)
        tlq, tll = load_quantiles('timesfm', 'log', o, sha_o)
        gq, gl = load_quantiles('t0gamma', 'log', o, sha_o)
        grq, grl = load_quantiles('t0gamma', 'raw', o, sha_o)
        tsq, tsl = load_quantiles('timestral', 'log', o, sha_o)
        f_log, f_asinh, _ = causal_weekday_fourier(prefix[o], o)
        cands19[o] = np.stack([
            base_all[o],
            at_quantile(tq, tl, 0.45), at_quantile(tq, tl, 0.50), at_quantile(tq, tl, 0.55), integral(tq, tl),
            at_quantile(tlq, tll, 0.45), at_quantile(tlq, tll, 0.50), at_quantile(tlq, tll, 0.55),
            at_quantile(gq, gl, 0.50), at_quantile(gq, gl, 0.55), integral(grq, grl),
            at_quantile(tsq, tsl, 0.50), at_quantile(tsq, tsl, 0.55),
            pool[o][..., 9],
            np.load(R50 / f'predictions/{o}/joint.npy'),
            np.load(R50 / f'predictions/{o}/median.npy'),
            np.load(R50 / f'predictions/{o}/mean.npy'),
            f_log, f_asinh,
        ], axis=-1)
    x19 = np.concatenate([cands19[o] for o in OUTER], axis=0)
    def obj_joint(w):
        w = np.clip(w, 0, None); w /= max(w.sum(), 1e-8)
        r = metrics(truth, np.maximum(x19 @ w, 0.0)) / baseline
        return 0.65 * r[0] + 0.35 * r[1]
    sol_j = minimize(obj_joint, np.ones(19) / 19, method='SLSQP', bounds=[(0, 1)] * 19,
                     constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}])
    wj = np.clip(sol_j.x, 0, None); wj /= wj.sum()
    rj = metrics(truth, x19 @ wj) / baseline

    write(OUT / 'capacity_diagnostic.json', dict(
        diagnostic_only=True,
        uses_outer_evaluation_labels=True,
        promotable=False,
        no_predictions_exported=True,
        expert_count=19,
        global_simplex_joint_mae_rmse_reduction_pct=dict(zip(METRICS, (100.0 * (1.0 - rj)).tolist())),
        note=(
            'Optimistically fits convex weights directly to the 3 outer forward windows (861, 1150, 1439); '
            'shows that within the 19-expert causal pool (4 foundation models x raw/log quantiles & integrals + '
            'LSTM + 3 state trees + 2 Fourier models), the global simplex ceiling is ~0.43% on MAE and ~0.93%-1.01% '
            'on RMSE, below +1.5% simultaneous improvement.'
        ),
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
