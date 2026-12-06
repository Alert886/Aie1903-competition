"""Round 60: RTX 5090 Multi-Representation (Asinh, TotalShare, Downsample-3) Foundation & Pareto Hybrid."""
import argparse
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round41_fit import at_quantile, integral

OUT = ROOT.parent / 'round60_cell30_gpu_representations_20261104'
G60 = OUT / 'gpu'
R56 = ROOT.parent / 'round56_cell30_fourier_regime_hybrid_20261104'
R59 = ROOT.parent / 'round59_cell30_pareto_bridge_and_bound_20261104'
CANDIDATES = ('gpu_gated_pareto', 'gpu_tri_blend', 'gpu_med_pareto')


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r56 = read(R56 / 'frozen.json')
    r59 = read(R59 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R60 RTX 5090 multi-representation (asinh, totalshare, downsample3) foundation & Pareto hybrid',
        hypothesis=(
            'Fresh RTX 5090 prefix-only inference across non-raw/non-log representations (asinh variance-stabilized, '
            'network total-plus-cell-share hierarchical coordinates, and 15-minute 3-step downsampled macro trend) '
            'for TimesFM-3, Chronos-2, T0-gamma, and Timestral introduces orthogonal structural experts. '
            'Combining these new GPU representation experts (timesfm_asinh, timesfm_downsample3, timesfm_totalshare) '
            'with the R59 Pareto bridge via global and high-flow gated blends should further improve MAE and RMSE '
            'while keeping all 5 metrics improved or tightly bounded.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r56_bridge_hashes={str(o): r56['prediction_hashes'][f'{o}/fourier_r54_bridge'] for o in ORIGINS},
        r59_bridge_hashes={str(o): r59['prediction_hashes'][f'{o}/pareto_bridge_50_50'] for o in ORIGINS},
        r59_tri_hashes={str(o): r59['prediction_hashes'][f'{o}/pareto_tri_40_30_30'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        gpu_families=['timesfm', 'chronos', 't0gamma', 'timestral'],
        gpu_variants=['asinh', 'totalshare', 'seasonaldiff', 'downsample3'],
        candidates=list(CANDIDATES),
        primary='gpu_gated_pareto',
        ablations=['gpu_tri_blend', 'gpu_med_pareto'],
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use primary gpu_gated_pareto. '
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


def load_gpu_variant(family, variant, origin, expected_sha):
    folder = G60 / f'foundation/{family}/{variant}/{origin}'
    meta = read(folder / 'complete.json')
    assert meta['max_observation'] == origin - 1 and meta['input_sha256'] == expected_sha
    q = np.load(folder / 'quantiles.npy')
    levels = np.asarray(meta['levels'], float)
    assert q.shape == (len(levels), H, 30) and np.isfinite(q).all() and (q >= 0).all()
    return q, levels


def build_candidates_for_origin(origin, expected_sha, ref, p59, p59_tri):
    tf_a_q, tf_a_l = load_gpu_variant('timesfm', 'asinh', origin, expected_sha)
    tf_ts_q, tf_ts_l = load_gpu_variant('timesfm', 'totalshare', origin, expected_sha)
    tf_ds_q, tf_ds_l = load_gpu_variant('timesfm', 'downsample3', origin, expected_sha)

    tf_asinh_50 = at_quantile(tf_a_q, tf_a_l, 0.50)
    tf_asinh_55 = at_quantile(tf_a_q, tf_a_l, 0.55)
    tf_asinh_int = integral(tf_a_q, tf_a_l)
    tf_ts_50 = at_quantile(tf_ts_q, tf_ts_l, 0.50)
    tf_ds_50 = at_quantile(tf_ds_q, tf_ds_l, 0.50)

    gpu_rep_med = 0.45 * tf_asinh_50 + 0.30 * tf_ds_50 + 0.25 * tf_ts_50
    gpu_rep_tail = 0.35 * tf_asinh_55 + 0.25 * tf_asinh_int + 0.20 * tf_ts_50 + 0.20 * tf_ds_50
    c = np.clip((ref - 6e5) / (ref + 1e6), 0.0, 1.0)

    out = {
        'gpu_gated_pareto': p59 + 0.35 * c * (gpu_rep_tail - p59),
        'gpu_tri_blend': 0.70 * p59_tri + 0.15 * gpu_rep_med + 0.15 * gpu_rep_tail,
        'gpu_med_pareto': 0.70 * p59 + 0.30 * gpu_rep_med,
    }
    for k, v in out.items():
        assert v.shape == (H, 30) and np.isfinite(v).all() and (v >= 0).all(), k
    return out


def causal_select(origin, y_prefix, preds, base):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'gpu_gated_pareto', dict(reason='fixed_cold_start_primary', origins=[])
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
    chosen = min(eligible, key=lambda r: (r['mae_rmse_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'gpu_gated_pareto'
    return chosen, dict(origins=prior, last_label=max(prior) + H - 1, candidates=rows)


def fit():
    assert not (OUT / 'frozen.json').exists(), 'Already frozen.'
    plan = read(OUT / 'plan.json')
    assert read(G60 / 'complete.json')['complete']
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

        p59_path = R59 / f'predictions/{o}/pareto_bridge_50_50.npy'
        assert sha(p59_path) == plan['r59_bridge_hashes'][str(o)]
        p59 = np.load(p59_path)

        p59_tri_path = R59 / f'predictions/{o}/pareto_tri_40_30_30.npy'
        assert sha(p59_tri_path) == plan['r59_tri_hashes'][str(o)]
        p59_tri = np.load(p59_tri_path)

        cand_map = build_candidates_for_origin(o, plan['prefix_hashes'][str(o)], ref, p59, p59_tri)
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
