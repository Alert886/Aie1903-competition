"""Round 63: Per-Cell Shrinkage-Regularized Expert Routing on Mature Prefix Blocks."""
import argparse
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round48_fit import load_quantiles
from round41_fit import at_quantile
from round50_state_trees import OUT as R50
from round56_fourier_regime_hybrid import causal_weekday_fourier, OUT as R56
from round60_gpu_representations import G60

OUT = ROOT.parent / 'round63_cell30_per_cell_shrinkage_routing_20261104'
CANDIDATES = ('cell_shrink_30', 'cell_shrink_20', 'prior_w0_only')
W0 = np.array([0.00, 0.45, 0.15, 0.10, 0.10, 0.05, 0.05, 0.00, 0.05, 0.05], float)
EXPERT_NAMES = [
    'R45_ref',
    'R56_fourier_bridge',
    'timesfm_raw_q50',
    'timesfm_log_q50',
    'timesfm_asinh_q50',
    'timesfm_totalshare_q50',
    't0gamma_log_q50',
    'timestral_log_q50',
    'weekday_fourier_log',
    'R50_mean_tree',
]


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r50 = read(R50 / 'frozen.json')
    r56 = read(R56 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R63 per-cell shrinkage-regularized expert routing on mature prefix blocks',
        hypothesis=(
            'Global weights force all 30 heterogeneous cells to share the same expert mixture. '
            'Evaluating a 10-expert multi-representation pool per cell on completed disjoint past blocks '
            '(strictly before origin) and shrinking empirical softmin weights (temperature=15) toward '
            'a robust global prior w0 allows each cell to favor its best representation (raw, log, asinh, '
            'totalshare, or Fourier) without cross-cell or future leakage.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r50_mean_hashes={str(o): r50['prediction_hashes'][f'{o}/mean'] for o in ORIGINS},
        r56_bridge_hashes={str(o): r56['prediction_hashes'][f'{o}/fourier_r54_bridge'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        experts=EXPERT_NAMES,
        prior_w0=W0.tolist(),
        softmin_temperature=15.0,
        candidates=list(CANDIDATES),
        primary='cell_shrink_30',
        ablations=['cell_shrink_20', 'prior_w0_only'],
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use primary cell_shrink_30. '
            'Once mature non-cold past origins exist (origins 1150, 1439), evaluate candidates on completed '
            'disjoint past blocks ending strictly before origin; pick lowest 0.5*(MAE_ratio + RMSE_ratio) '
            'among candidates with >=4 improved metrics and max relative metric ratio <= 1.008; '
            'otherwise fall back to primary.'
        ),
        target_mae_ratio=0.985,
        target_rmse_ratio=0.985,
        max_other_metric_ratio=1.008,
        no_current_or_future_labels=True,
        no_outer_hyperparameter_tuning=True,
        all_history_previously_exposed=True,
        chronological_weekday_validation=True,
        weekend_generalization_proven=False,
        official_scores_used_for_fit=False,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def build_expert_pool(y_prefix, origin, expected_sha, ref):
    tq, tl = load_quantiles('timesfm', 'raw', origin, expected_sha)
    tlq, tll = load_quantiles('timesfm', 'log', origin, expected_sha)
    gq, gl = load_quantiles('t0gamma', 'log', origin, expected_sha)
    tsq, tsl = load_quantiles('timestral', 'log', origin, expected_sha)

    tf_a_q = np.load(G60 / f'foundation/timesfm/asinh/{origin}/quantiles.npy')
    tf_a_l = np.asarray(read(G60 / f'foundation/timesfm/asinh/{origin}/complete.json')['levels'], float)
    tf_ts_q = np.load(G60 / f'foundation/timesfm/totalshare/{origin}/quantiles.npy')
    tf_ts_l = np.asarray(read(G60 / f'foundation/timesfm/totalshare/{origin}/complete.json')['levels'], float)

    f_log, _, _ = causal_weekday_fourier(y_prefix, origin)
    r56_br = np.load(R56 / f'predictions/{origin}/fourier_r54_bridge.npy')
    r50_m = np.load(R50 / f'predictions/{origin}/mean.npy')

    pool = np.stack([
        ref,
        r56_br,
        at_quantile(tq, tl, 0.50),
        at_quantile(tlq, tll, 0.50),
        at_quantile(tf_a_q, tf_a_l, 0.50),
        at_quantile(tf_ts_q, tf_ts_l, 0.50),
        at_quantile(gq, gl, 0.50),
        at_quantile(tsq, tsl, 0.50),
        f_log,
        r50_m,
    ], axis=-1)
    assert pool.shape == (H, 30, len(EXPERT_NAMES)) and np.isfinite(pool).all() and (pool >= 0).all()
    return pool


def fit_cell_weights(origin, y_prefix, pools):
    prior = mature(origin)
    assert all(s + H <= origin for s in prior)
    if not prior:
        return np.tile(W0, (30, 1))
    y_past = np.concatenate([y_prefix[s:s + H] for s in prior], axis=0)
    x_past = np.concatenate([pools[s] for s in prior], axis=0)
    w_emp = np.zeros((30, len(EXPERT_NAMES)), float)
    for c in range(30):
        yc = y_past[:, c]
        errs = np.array([
            0.5 * np.mean(np.abs(x_past[:, c, k] - yc))
            + 0.5 * np.sqrt(np.mean((x_past[:, c, k] - yc) ** 2))
            for k in range(len(EXPERT_NAMES))
        ])
        rel = errs / max(float(errs.min()), 1.0) - 1.0
        logits = np.clip(-15.0 * rel, -50.0, 0.0)
        w = np.exp(logits)
        w_emp[c] = w / w.sum()
    return w_emp


def apply_cell_weights(pool_o, w_matrix):
    p = np.einsum('hck,ck->hc', pool_o, w_matrix)
    assert p.shape == (H, 30) and np.isfinite(p).all() and (p >= 0).all()
    return p


def causal_select(origin, y_prefix, preds, base):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'cell_shrink_30', dict(reason='fixed_cold_start_primary', origins=[])
    truth = np.concatenate([y_prefix[s:s + H] for s in prior])
    b_score = metrics(truth, np.concatenate([base[s] for s in prior]))
    rows = []
    for name in CANDIDATES:
        v = metrics(truth, np.concatenate([preds[name][s] for s in prior]))
        ratios = v / b_score
        qualifies = bool((v < b_score).sum() >= 4 and max(ratios) <= 1.008)
        rows.append(dict(
            candidate=name,
            mae_rmse_ratio=float(0.5 * (ratios[0] + ratios[1])),
            mean_ratio=float(ratios.mean()),
            improved_metrics=int((v < b_score).sum()),
            qualifies=qualifies,
            ratios=ratios.tolist(),
        ))
    eligible = [r for r in rows if r['qualifies']]
    chosen = min(eligible, key=lambda r: (r['mae_rmse_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'cell_shrink_30'
    return chosen, dict(origins=prior, last_label=max(prior) + H - 1, candidates=rows)


def fit():
    assert not (OUT / 'frozen.json').exists(), 'Already frozen.'
    plan = read(OUT / 'plan.json')
    preds = {k: {} for k in (*CANDIDATES, 'causal_selected')}
    base = {}
    pools = {}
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

        pools[o] = build_expert_pool(y_prefix, o, plan['prefix_hashes'][str(o)], ref)
        w_emp = fit_cell_weights(o, y_prefix, pools)
        w30 = 0.70 * W0[None, :] + 0.30 * w_emp
        w20 = 0.80 * W0[None, :] + 0.20 * w_emp
        w00 = np.tile(W0, (30, 1))

        preds['cell_shrink_30'][o] = apply_cell_weights(pools[o], w30)
        preds['cell_shrink_20'][o] = apply_cell_weights(pools[o], w20)
        preds['prior_w0_only'][o] = apply_cell_weights(pools[o], w00)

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
            mature_origins=mature(o),
            mean_cell_weights_30=w30.mean(0).tolist(),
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
