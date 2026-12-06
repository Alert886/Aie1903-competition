"""Round 64: Datadog Toto-2-1B, Toto-2-22M, and T0-beta Multi-Family Integration on RTX 5090."""
import argparse
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round41_fit import at_quantile, integral

OUT = ROOT.parent / 'round64_cell30_toto2_t0beta_families_20261104'
G64 = OUT / 'gpu'
R56 = ROOT.parent / 'round56_cell30_fourier_regime_hybrid_20261104'
R59 = ROOT.parent / 'round59_cell30_pareto_bridge_and_bound_20261104'
R60 = ROOT.parent / 'round60_cell30_gpu_representations_20261104'
R61 = ROOT.parent / 'round61_cell30_cell_scale_calibrated_gpu_pareto_20261104'
CANDIDATES = ('toto2_gated_r60', 'toto2_gated_r61', 'toto2_r56_bridge')


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r56 = read(R56 / 'frozen.json')
    r60 = read(R60 / 'frozen.json')
    r61 = read(R61 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R64 Datadog Toto-2-1B, Toto-2-22M, and T0-beta multi-family integration on RTX 5090',
        hypothesis=(
            'Introducing genuinely new pretrained foundation model families (Datadog Toto-2-1B across '
            'raw/asinh/log x joint/uni representations, Toto-2-22M, and T0-beta) on the exact same '
            'truncated prefix files provides independent distributional predictions. Toto-2-1B joint '
            'median strongly improves low/mid-flow MAPE and Masked>=300k, while Toto-2-1B joint q55 '
            'strongly reduces high-flow RMSE. Combining Toto-2-1B with R60/R61/R56 via a smooth '
            'predicted-flow gate c = clip((ref - 5e5)/(ref + 8e5), 0, 1) should simultaneously improve '
            'all 5 metrics while pushing MAE and RMSE further.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r56_bridge_hashes={str(o): r56['prediction_hashes'][f'{o}/fourier_r54_bridge'] for o in ORIGINS},
        r60_gpu_hashes={str(o): r60['prediction_hashes'][f'{o}/gpu_gated_pareto'] for o in ORIGINS},
        r61_cal_hashes={str(o): r61['prediction_hashes'][f'{o}/cal_gpu_pareto_25'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        gpu_families=['toto1b', 'toto22m', 't0beta'],
        candidates=list(CANDIDATES),
        primary='toto2_gated_r60',
        ablations=['toto2_gated_r61', 'toto2_r56_bridge'],
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use primary toto2_gated_r60. '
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


def load_toto_variant(model_tag, tr_gr, origin, expected_sha):
    folder = G64 / f'foundation/{model_tag}/{tr_gr}/{origin}'
    meta = read(folder / 'complete.json')
    assert meta['max_observation'] == origin - 1 and meta['input_sha256'] == expected_sha
    q = np.load(folder / 'quantiles.npy')
    levels = np.asarray(meta['levels'], float)
    assert q.shape == (len(levels), H, 30) and np.isfinite(q).all() and (q >= 0).all()
    return q, levels


def build_candidates_for_origin(origin, expected_sha, ref, p56, p60, p61):
    t1_rj_q, t1_rj_l = load_toto_variant('toto1b', 'raw_joint', origin, expected_sha)
    t1_aj_q, t1_aj_l = load_toto_variant('toto1b', 'asinh_joint', origin, expected_sha)
    t1_lj_q, t1_lj_l = load_toto_variant('toto1b', 'log_joint', origin, expected_sha)

    toto_med = (
        at_quantile(t1_rj_q, t1_rj_l, 0.50)
        + at_quantile(t1_aj_q, t1_aj_l, 0.50)
        + at_quantile(t1_lj_q, t1_lj_l, 0.50)
    ) / 3.0
    toto_q55 = (
        at_quantile(t1_rj_q, t1_rj_l, 0.55)
        + at_quantile(t1_aj_q, t1_aj_l, 0.55)
        + at_quantile(t1_lj_q, t1_lj_l, 0.55)
    ) / 3.0

    c = np.clip((ref - 5e5) / (ref + 8e5), 0.0, 1.0)
    out = {
        'toto2_gated_r60': p60 + 0.25 * (1.0 - c) * (toto_med - p60) + 0.25 * c * (toto_q55 - p60),
        'toto2_gated_r61': p61 + 0.25 * (1.0 - c) * (toto_med - p61) + 0.25 * c * (toto_q55 - p61),
        'toto2_r56_bridge': p56 + 0.25 * (1.0 - c) * (toto_med - p56) + 0.35 * c * (toto_q55 - p56),
    }
    for k, v in out.items():
        assert v.shape == (H, 30) and np.isfinite(v).all() and (v >= 0).all(), k
    return out


def causal_select(origin, y_prefix, preds, base):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'toto2_gated_r60', dict(reason='fixed_cold_start_primary', origins=[])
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
    chosen = min(eligible, key=lambda r: (r['mae_rmse_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'toto2_gated_r60'
    return chosen, dict(origins=prior, last_label=max(prior) + H - 1, candidates=rows)


def fit():
    assert not (OUT / 'frozen.json').exists(), 'Already frozen.'
    plan = read(OUT / 'plan.json')
    assert read(G64 / 'complete.json')['complete']
    preds = {k: {} for k in (*CANDIDATES, 'causal_selected')}
    base = {}
    records = []
    hashes = {}
    for o in ORIGINS:
        prefix_path = R48 / f'prefix_{o}.csv'
        assert sha(prefix_path) == plan['prefix_hashes'][str(o)]
        y_prefix = pd.read_csv(prefix_path).iloc[:, 1:].to_numpy(float)

        ref_path = R48 / f'predictions/{o}/R45_style_causal_rebuild.npy'
        assert sha(ref_path) == plan['reference_hashes'][str(o)]
        ref = np.load(ref_path)
        base[o] = ref

        p56_path = R56 / f'predictions/{o}/fourier_r54_bridge.npy'
        assert sha(p56_path) == plan['r56_bridge_hashes'][str(o)]
        p56 = np.load(p56_path)

        p60_path = R60 / f'predictions/{o}/gpu_gated_pareto.npy'
        assert sha(p60_path) == plan['r60_gpu_hashes'][str(o)]
        p60 = np.load(p60_path)

        p61_path = R61 / f'predictions/{o}/cal_gpu_pareto_25.npy'
        assert sha(p61_path) == plan['r61_cal_hashes'][str(o)]
        p61 = np.load(p61_path)

        cand_map = build_candidates_for_origin(o, plan['prefix_hashes'][str(o)], ref, p56, p60, p61)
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
