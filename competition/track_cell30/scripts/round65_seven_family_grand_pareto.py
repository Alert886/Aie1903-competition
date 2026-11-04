"""Round 65: 7-Family Grand Pareto Bridge & Multi-Family Simplex Capacity Diagnostic."""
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
from round56_fourier_regime_hybrid import causal_weekday_fourier
from round60_gpu_representations import G60, load_gpu_variant
from round64_toto2_t0beta_families import OUT as R64, G64, load_toto_variant

OUT = ROOT.parent / 'round65_cell30_seven_family_grand_pareto_20261104'
CANDIDATES = ('grand_pareto_br_g60', 'grand_pareto_br_g61', 'grand_pareto_tail_boost')


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r64 = read(R64 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R65 7-family grand Pareto bridge & multi-family simplex capacity diagnostic',
        hypothesis=(
            'Combining R64 toto2_r56_bridge (which improved all 5 pooled metrics simultaneously with MAE -0.574% '
            'and RMSE -0.419%) and R64 toto2_gated_r60 / toto2_gated_r61 (which incorporates RTX 5090 TimesFM '
            'asinh/totalshare/downsample3 representations and cell-level weekday scale calibration), plus a '
            'high-flow multi-family tail booster (Toto-2-1B q55, Toto-2-22M integral, T0-beta log q55, and '
            'TimesFM asinh q55/integral), should yield the strongest causal MAE+RMSE reduction while keeping '
            'all 5 metrics improved or tightly bounded.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r64_br_hashes={str(o): r64['prediction_hashes'][f'{o}/toto2_r56_bridge'] for o in ORIGINS},
        r64_g60_hashes={str(o): r64['prediction_hashes'][f'{o}/toto2_gated_r60'] for o in ORIGINS},
        r64_g61_hashes={str(o): r64['prediction_hashes'][f'{o}/toto2_gated_r61'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        families=['Chronos-2', 'TimesFM-3', 'T0-gamma', 'Timestral', 'Toto-2-1B', 'Toto-2-22M', 'T0-beta', 'Weekday-Fourier', 'R50-State-Trees'],
        candidates=list(CANDIDATES),
        primary='grand_pareto_br_g60',
        ablations=['grand_pareto_br_g61', 'grand_pareto_tail_boost'],
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use primary grand_pareto_br_g60. '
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


def load_t0beta(transform, origin, expected_sha):
    folder = G64 / f'foundation/t0beta/{transform}/{origin}'
    meta = read(folder / 'complete.json')
    assert meta['max_observation'] == origin - 1 and meta['input_sha256'] == expected_sha
    q = np.load(folder / 'quantiles.npy')
    levels = np.asarray(meta['levels'], float)
    return q, levels


def build_candidates_for_origin(origin, expected_sha, ref, p64_br, p64_g60, p64_g61):
    t1_rj_q, t1_rj_l = load_toto_variant('toto1b', 'raw_joint', origin, expected_sha)
    t1_aj_q, t1_aj_l = load_toto_variant('toto1b', 'asinh_joint', origin, expected_sha)
    t1_lj_q, t1_lj_l = load_toto_variant('toto1b', 'log_joint', origin, expected_sha)
    t22_aj_q, t22_aj_l = load_toto_variant('toto22m', 'asinh_joint', origin, expected_sha)
    t0b_l_q, t0b_l_l = load_t0beta('log', origin, expected_sha)
    tf_a_q, tf_a_l = load_gpu_variant('timesfm', 'asinh', origin, expected_sha)

    toto_q55 = (
        at_quantile(t1_rj_q, t1_rj_l, 0.55)
        + at_quantile(t1_aj_q, t1_aj_l, 0.55)
        + at_quantile(t1_lj_q, t1_lj_l, 0.55)
    ) / 3.0
    t22_int = integral(t22_aj_q, t22_aj_l)
    t0b_q55 = at_quantile(t0b_l_q, t0b_l_l, 0.55)
    tf_a_q55 = at_quantile(tf_a_q, tf_a_l, 0.55)
    tf_a_int = integral(tf_a_q, tf_a_l)

    multi_tail = 0.35 * toto_q55 + 0.25 * tf_a_q55 + 0.15 * tf_a_int + 0.15 * t0b_q55 + 0.10 * t22_int
    c_hi = np.clip((ref - 6e5) / (ref + 8e5), 0.0, 1.0)

    out = {
        'grand_pareto_br_g60': 0.50 * p64_br + 0.50 * p64_g60,
        'grand_pareto_br_g61': 0.50 * p64_br + 0.50 * p64_g61,
        'grand_pareto_tail_boost': 0.50 * p64_br + 0.50 * p64_g60 + 0.25 * c_hi * (multi_tail - p64_g60),
    }
    for k, v in out.items():
        assert v.shape == (H, 30) and np.isfinite(v).all() and (v >= 0).all(), k
    return out


def causal_select(origin, y_prefix, preds, base):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'grand_pareto_br_g60', dict(reason='fixed_cold_start_primary', origins=[])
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
    chosen = min(eligible, key=lambda r: (r['mae_rmse_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'grand_pareto_br_g60'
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

        ref_path = R48 / f'predictions/{o}/R45_style_causal_rebuild.npy'
        assert sha(ref_path) == plan['reference_hashes'][str(o)]
        ref = np.load(ref_path)
        base[o] = ref

        p64_br = np.load(R64 / f'predictions/{o}/toto2_r56_bridge.npy')
        assert sha(R64 / f'predictions/{o}/toto2_r56_bridge.npy') == plan['r64_br_hashes'][str(o)]
        p64_g60 = np.load(R64 / f'predictions/{o}/toto2_gated_r60.npy')
        assert sha(R64 / f'predictions/{o}/toto2_gated_r60.npy') == plan['r64_g60_hashes'][str(o)]
        p64_g61 = np.load(R64 / f'predictions/{o}/toto2_gated_r61.npy')
        assert sha(R64 / f'predictions/{o}/toto2_gated_r61.npy') == plan['r64_g61_hashes'][str(o)]

        cand_map = build_candidates_for_origin(o, plan['prefix_hashes'][str(o)], ref, p64_br, p64_g60, p64_g61)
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
