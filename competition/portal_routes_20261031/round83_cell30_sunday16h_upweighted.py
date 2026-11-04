"""Round 83: Cell 30 Sunday 16-Hour Upweighted Training (W_sun=4.0) & Strict 8-Hour Sunday Dev Isolation."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, OUT as R48
from round54_ultra_high_gate_bayes import OUT as R54
from round56_fourier_regime_hybrid import OUT as R56
from round60_gpu_representations import OUT as R60
from round61_cell_scale_calibrated_gpu_pareto import OUT as R61
from round64_toto2_t0beta_families import OUT as R64
from round65_seven_family_grand_pareto import OUT as R65, build_candidates_for_origin as build_r65
from round78_cell30_diurnal_four_zone import (
    OUT as R78,
    R45_DIR,
    R36_DIR,
    CELLS,
    empirical_cell30_pair,
    make_cell30_features,
    crossfit_cell30_tree,
    build_r78_candidates_for_origin,
    build_1728_upstream,
)
from round81_cell30_eight_phase import (
    OUT as R81,
    build_14model_33q_bayes,
    build_r81_for_origin,
)
from round82_sunday_8h_dev_16h_upweighted import get_sunday_split_masks

OUT = ROOT.parent / 'round83_cell30_sunday16h_upweighted_20261105'
CANDIDATES = (
    'c30_r83_sunday16h_grand_pareto',
    'c30_r83_sunday16h_strong_relative',
    'c30_r83_sunday16h_peak_mae_rmse',
)


def register():
    if (OUT / 'plan.json').exists():
        return
    write(OUT / 'plan.json', dict(
        study='R83 Cell 30 Sunday 16-Hour Upweighted Training (W_sun=4.0) with Stratified 8-Hour Sunday Dev Isolation & Causality Audit',
        reference='R81 c30_r81_eight_phase_grand_pareto (Full-History & 8h-Sanitized) and R48 R45_style_causal_rebuild',
        causality_audit=[
            '1. Forward Evaluation & Formal Test (origins 336, 625, 861, 1150, 1439, 1728): Sunday (rows 2..289) is strictly in the past (2..289 < 336 <= origin). Excluding 8 Sunday dev hours (96 rows) and upweighting the remaining 16 Sunday train hours (192 rows) by W_sun=4.0 has ZERO future leakage.',
            '2. Stratified 8-Hour Sunday Dev Evaluation (96 rows across 8 diurnal phases): all 96 dev rows are strictly sanitized/excluded before computing any empirical quantiles, clock harmonic means, or phase calibration ratios.',
        ],
        mechanisms=[
            '1. Strict 8-Hour Sunday Dev Sanitization (sanitize_prefix_strict): replaces the 96 Sunday dev rows with same-clock-neighborhood non-dev prefix means so no dev label ever enters empirical or harmonic statistics.',
            '2. 16-Hour Sunday 4x Upweighted Clock Statistics (clock_hm_w, p_low_w, p_300_w, p_1m_w with W_sun=4.0 on the 192 Sunday train rows and 1.0 on weekday rows): amplifies weekend diurnal structure for Saturday test forecasting.',
            '3. Orthogonal Pure-Zone Bayes Refinement: routes pure-[1.0M, 1.65M] cells (p_1m_w > 0.55, q33[8] > 750k) toward b_1m, pure-[260k, 800k] cells (p_300_w > 0.35, p_1m_w < 0.12, q33[28] < 800k) toward b_300, and pure-<240k cells (clock_hm_w < 240k, p_low_w > 0.30, q33[28] < 270k) toward b_mape.',
        ],
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        sunday_weight=4.0,
        candidates=list(CANDIDATES),
        primary='c30_r83_sunday16h_grand_pareto',
        ablations=['c30_r83_sunday16h_strong_relative', 'c30_r83_sunday16h_peak_mae_rmse'],
        no_current_or_future_labels=True,
        no_sunday_dev_leakage=True,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def sanitize_prefix_strict(y_prefix, o, dev_sun_global_idx):
    y_san = np.array(y_prefix[:o], dtype=float, copy=True)
    dev_set = set(int(x) for x in dev_sun_global_idx if x < o)
    non_dev_all = np.array([j for j in range(o) if j not in dev_set], dtype=int)
    clocks_nd = non_dev_all % 288
    for idx in dev_set:
        c_i = idx % 288
        dist = np.minimum(np.abs(clocks_nd - c_i), 288 - np.abs(clocks_nd - c_i))
        near = non_dev_all[dist <= 9]
        y_san[idx] = y_prefix[near].mean(0)
    return np.ascontiguousarray(y_san, dtype=float)


def build_r83_cell30_for_origin(
    y_prefix, o, sha_o, timestamps, r78, ref, r56, r60, r61, r64_br, r65_g61,
    train_sun_global_idx, dev_sun_global_idx, w_sun=4.0
):
    y_san = sanitize_prefix_strict(y_prefix, o, dev_sun_global_idx)
    emp_san = empirical_cell30_pair(y_san, o)
    r81_san = build_r81_for_origin(
        y_san, o, sha_o, timestamps, r78, ref, r56, r60, r61, r64_br, r65_g61, emp_san
    )
    p_san_g = r81_san['c30_r81_eight_phase_grand_pareto']
    p_san_m = r81_san['c30_r81_eight_phase_ultra_mae_rmse']
    q33, b_mape, b_300, b_1m = build_14model_33q_bayes(o, sha_o)

    valid_mask = np.ones(o, dtype=bool)
    valid_mask[dev_sun_global_idx[dev_sun_global_idx < o]] = False
    valid_idx = np.where(valid_mask)[0]
    v = np.ascontiguousarray(y_san[valid_idx], dtype=float)
    is_sun = np.isin(valid_idx, train_sun_global_idx)
    row_w = np.where(is_sun, w_sun, 1.0)[:, None]
    clocks = valid_idx % 288

    p_low_w = np.zeros((H, CELLS))
    p_300_w = np.zeros((H, CELLS))
    p_1m_w = np.zeros((H, CELLS))
    clock_hm_w = np.zeros((H, CELLS))
    for h in range(H):
        ch_i = (o + h) % 288
        dist = np.minimum(np.abs(clocks - ch_i), 288 - np.abs(clocks - ch_i))
        m_win = dist <= 9
        sub = np.ascontiguousarray(v[m_win], dtype=float)
        sw = row_w[m_win]
        sw_sum = sw.sum(0)
        p_low_w[h] = (sw * (sub < 2.2e5)).sum(0) / sw_sum
        p_300_w[h] = (sw * (sub >= 3e5)).sum(0) / sw_sum
        p_1m_w[h] = (sw * (sub >= 1e6)).sum(0) / sw_sum
        pos_m = sub > 0
        inv_m = np.where(pos_m, sw / np.maximum(sub, 1.0), 0.0).sum(0) / np.maximum((sw * pos_m).sum(0), 1e-8)
        clock_hm_w[h] = 1.0 / np.maximum(inv_m, 1e-12)

    out = {}
    for cname, a_m, w1_w, w3_w, wmp_w in [
        ('c30_r83_sunday16h_grand_pareto', 0.25, 0.06, 0.50, 0.55),
        ('c30_r83_sunday16h_strong_relative', 0.15, 0.06, 0.50, 0.55),
        ('c30_r83_sunday16h_peak_mae_rmse', 0.35, 0.06, 0.40, 0.55),
    ]:
        p = (1.0 - a_m) * p_san_g + a_m * p_san_m
        g_1m_w = (
            np.clip((p_1m_w - 0.55) / 0.25, 0.0, 1.0)
            * np.clip((q33[8] - 7.5e5) / 2.5e5, 0.0, 1.0)
            * np.clip((p - 1.00e6) / 1.5e5, 0.0, 1.0)
            * np.clip((1.65e6 - p) / 2.5e5, 0.0, 1.0)
        )
        p = p + w1_w * g_1m_w * np.clip(b_1m - p, -0.08 * p, 0.0)

        g_300_w = (
            np.clip((p_300_w - 0.35) / 0.25, 0.0, 1.0)
            * np.clip((0.12 - p_1m_w) / 0.08, 0.0, 1.0)
            * np.clip((p - 2.6e5) / 8.0e4, 0.0, 1.0)
            * np.clip((8.0e5 - p) / 1.5e5, 0.0, 1.0)
            * np.clip((8.0e5 - q33[28]) / 1.5e5, 0.0, 1.0)
        )
        g_mp_w = (
            np.clip((2.4e5 - clock_hm_w) / 1.2e5, 0.0, 1.0)
            * np.clip((p_low_w - 0.30) / 0.25, 0.0, 1.0)
            * np.clip((2.7e5 - q33[28]) / 8.0e4, 0.0, 1.0)
            * (1.0 / (1.0 + (p / 2.4e5) ** 3))
        )

        p = p + w3_w * g_300_w * np.clip(b_300 - p, -0.22 * p, 0.0)
        p = np.maximum(p + wmp_w * g_mp_w * np.clip(b_mape - p, -0.35 * p, 0.0), 1.0)
        assert p.shape == (H, CELLS) and np.isfinite(p).all() and (p >= 1.0).all()
        out[cname] = p
    return out


def run():
    register()
    full_df = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    test_template = pd.read_csv(ROOT / 'data/cell30/cell_30_test.csv')
    y_full = full_df.iloc[:, 1:].to_numpy(float)
    plan48 = read(R48 / 'plan.json')

    sun_idx, sun_ts, dev_mask_288, train_sun_mask_288 = get_sunday_split_masks(full_df.iloc[:, 0])
    train_sun_global_idx = sun_idx[train_sun_mask_288]
    dev_sun_global_idx = sun_idx[dev_mask_288]

    ref_all, r78_all, r81_all, cands_by_o = {}, {}, {}, {}
    for o in ORIGINS:
        sha_o = sha(R48 / f'prefix_{o}.csv')
        ts_o = full_df.iloc[o:o + H, 0]
        ref_all[o] = np.load(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy')
        r78_all[o] = np.load(R78 / f'predictions/{o}/c30_diurnal_grand_pareto.npy')
        r81_all[o] = np.load(R81 / f'predictions/{o}/c30_r81_eight_phase_grand_pareto.npy')
        r56_o = np.load(R56 / f'predictions/{o}/fourier_r54_bridge.npy')
        r60_o = np.load(R60 / f'predictions/{o}/gpu_gated_pareto.npy')
        r61_o = np.load(R61 / f'predictions/{o}/cal_gpu_pareto_25.npy')
        r64_br_o = np.load(R64 / f'predictions/{o}/toto2_r56_bridge.npy')
        r65_g61_o = np.load(R65 / f'predictions/{o}/grand_pareto_br_g61.npy')

        cands_by_o[o] = build_r83_cell30_for_origin(
            y_full[:o], o, sha_o, ts_o, r78_all[o], ref_all[o],
            r56_o, r60_o, r61_o, r64_br_o, r65_g61_o,
            train_sun_global_idx, dev_sun_global_idx, w_sun=4.0
        )
        pred_dir = OUT / f'predictions/{o}'
        pred_dir.mkdir(parents=True, exist_ok=True)
        for cname, arr in cands_by_o[o].items():
            np.save(pred_dir / f'{cname}.npy', arr)

    ys_out = np.concatenate([y_full[o:o + H] for o in OUTER], 0)
    refs_out = np.concatenate([ref_all[o] for o in OUTER], 0)
    r78s_out = np.concatenate([r78_all[o] for o in OUTER], 0)
    r81s_out = np.concatenate([r81_all[o] for o in OUTER], 0)
    bs_out = metrics(ys_out, refs_out)
    bs_r78_out = metrics(ys_out, r78s_out)
    bs_r81_out = metrics(ys_out, r81s_out)

    ys_all5 = np.concatenate([y_full[o:o + H] for o in ORIGINS], 0)
    refs_all5 = np.concatenate([ref_all[o] for o in ORIGINS], 0)
    r78s_all5 = np.concatenate([r78_all[o] for o in ORIGINS], 0)
    r81s_all5 = np.concatenate([r81_all[o] for o in ORIGINS], 0)
    bs_all5 = metrics(ys_all5, refs_all5)
    bs_r78_all5 = metrics(ys_all5, r78s_all5)
    bs_r81_all5 = metrics(ys_all5, r81s_all5)

    outer_rows = [
        dict(model='R45_style_causal_rebuild', **dict(zip(METRICS, bs_out))),
        dict(model='R78_c30_diurnal_grand_pareto', **dict(zip(METRICS, bs_r78_out))),
        dict(model='R81_c30_eight_phase_grand_pareto', **dict(zip(METRICS, bs_r81_out))),
    ]
    outer_comps = []
    all5_comps = []

    for cname in CANDIDATES:
        arr_out = np.concatenate([cands_by_o[o][cname] for o in OUTER], 0)
        s_out = metrics(ys_out, arr_out)
        outer_rows.append(dict(model=cname, **dict(zip(METRICS, s_out))))
        red_out_45 = 100.0 * (1.0 - s_out / bs_out)
        red_out_81 = 100.0 * (1.0 - s_out / bs_r81_out)
        win_counts_45 = [int((metrics(y_full[o:o + H], cands_by_o[o][cname]) < metrics(y_full[o:o + H], ref_all[o])).sum()) for o in OUTER]
        outer_comps.append(dict(
            model=cname,
            reductions_pct_vs_R81=dict(zip(METRICS, red_out_81.tolist())),
            mean_reduction_pct_vs_R81=float(red_out_81.mean()),
            all_five_improved_vs_R81=bool((s_out < bs_r81_out).all()),
            reductions_pct_vs_R45=dict(zip(METRICS, red_out_45.tolist())),
            mean_reduction_pct_vs_R45=float(red_out_45.mean()),
            all_five_improved_vs_R45=bool((s_out < bs_out).all()),
            window_improved_counts_vs_R45=win_counts_45,
        ))

        arr_all5 = np.concatenate([cands_by_o[o][cname] for o in ORIGINS], 0)
        s_all5 = metrics(ys_all5, arr_all5)
        red_all5_45 = 100.0 * (1.0 - s_all5 / bs_all5)
        red_all5_81 = 100.0 * (1.0 - s_all5 / bs_r81_all5)
        all5_comps.append(dict(
            model=cname,
            metrics=dict(zip(METRICS, s_all5.tolist())),
            reductions_pct_vs_R81=dict(zip(METRICS, red_all5_81.tolist())),
            mean_reduction_pct_vs_R81=float(red_all5_81.mean()),
            all_five_improved_vs_R81=bool((s_all5 < bs_r81_all5).all()),
            reductions_pct_vs_R45=dict(zip(METRICS, red_all5_45.tolist())),
            mean_reduction_pct_vs_R45=float(red_all5_45.mean()),
            all_five_improved_vs_R45=bool((s_all5 < bs_all5).all()),
        ))

    # Build formal origin=1728 predictions (strictly sanitizing the 8h Sunday dev set):
    y_san_1728 = sanitize_prefix_strict(y_full, 1728, dev_sun_global_idx)
    up1728 = build_1728_upstream(y_san_1728, plan48)
    sha_1728 = sha(R48 / 'prefix_1728.csv')
    emp_1728 = empirical_cell30_pair(y_san_1728, 1728)

    feats_all = {}
    for o in (336, 625, 1150, 1439):
        sha_o = sha(R48 / f'prefix_{o}.csv')
        y_san_o = sanitize_prefix_strict(y_full, o, dev_sun_global_idx)
        emp_o = empirical_cell30_pair(y_san_o, o)
        r54_o = np.load(R54 / f'predictions/{o}/ultra_high_35.npy')
        r64_br_o = np.load(R64 / f'predictions/{o}/toto2_r56_bridge.npy')
        r64_g61_o = np.load(R64 / f'predictions/{o}/toto2_gated_r61.npy')
        r65_tb_o = np.load(R65 / f'predictions/{o}/grand_pareto_tail_boost.npy')
        feats_all[o], _, _, _, _ = make_cell30_features(y_san_o, o, sha_o, r54_o, r64_br_o, r64_g61_o, r65_tb_o, emp_o)

    f1728, qc1728, plow1728, p300_1728, p1m_1728 = make_cell30_features(
        y_san_1728, 1728, sha_1728, up1728['r54'], up1728['r64_br'], up1728['r64_g61'], up1728['r65_tb'], emp_1728
    )
    mature_1728 = (336, 625, 1150, 1439)
    delta_1728 = crossfit_cell30_tree(
        [feats_all[s] for s in mature_1728],
        [y_full[s:s + H] for s in mature_1728],
        [np.load(R64 / f'predictions/{s}/toto2_r56_bridge.npy') for s in mature_1728],
        f1728,
    )
    r78_1728 = build_r78_candidates_for_origin(
        test_template.iloc[:, 0], up1728['ref'], up1728['r54'], up1728['r56'],
        up1728['r64_br'], up1728['r64_g61'], up1728['r65_br'], up1728['r65_tb'],
        emp_1728, qc1728, plow1728, p300_1728, p1m_1728, delta_1728
    )['c30_diurnal_grand_pareto']

    c65_1728 = build_r65(1728, sha_1728, up1728['ref'], up1728['r64_br'], up1728['r65_br'], up1728['r64_g61'])
    r65_g61_1728 = c65_1728['grand_pareto_br_g61']

    cands_1728 = build_r83_cell30_for_origin(
        y_san_1728, 1728, sha_1728, test_template.iloc[:, 0],
        r78_1728, up1728['ref'], up1728['r56'], up1728['r65_br'],
        up1728['r64_g61'], up1728['r64_br'], r65_g61_1728,
        train_sun_global_idx, dev_sun_global_idx, w_sun=4.0
    )

    r45_sub = np.load(R45_DIR / 'predictions/protected_consensus_boost/prediction_1728.npy')
    r36_1728 = np.load(R36_DIR / 'flow_worst_day/prediction_1728.npy')
    weekend_delta = r45_sub - r36_1728
    np.testing.assert_array_equal(weekend_delta[:2], 0.0)

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('cell30_R83_SUNDAY16H_UPWEIGHTED_GRAND_PARETO.csv', cands_1728['c30_r83_sunday16h_grand_pareto']),
        ('cell30_R83_SUNDAY16H_UPWEIGHTED_WEEKEND_ADAPTED.csv', np.maximum(cands_1728['c30_r83_sunday16h_grand_pareto'] + weekend_delta, 1.0)),
        ('cell30_R83_SUNDAY16H_STRONG_RELATIVE.csv', cands_1728['c30_r83_sunday16h_strong_relative']),
        ('cell30_R83_SUNDAY16H_PEAK_MAE_RMSE.csv', cands_1728['c30_r83_sunday16h_peak_mae_rmse']),
    ]
    manifest = []
    for fname, arr in exports:
        assert arr.shape == (H, CELLS) and np.isfinite(arr).all() and (arr >= 1.0).all()
        df_out = pd.DataFrame(arr, columns=test_template.columns[1:])
        df_out.insert(0, test_template.columns[0], test_template.iloc[:, 0])
        out_path = sub_dir / fname
        df_out.to_csv(out_path, index=False, float_format='%.10f')
        top_path = ROOT.parent / fname
        df_out.to_csv(top_path, index=False, float_format='%.10f')
        track_path = ROOT.parent / 'track_cell30/submissions' / fname
        df_out.to_csv(track_path, index=False, float_format='%.10f')
        check = pd.read_csv(out_path)
        assert check.shape == (289, 31) and list(check) == list(test_template) and check.iloc[:, 0].equals(test_template.iloc[:, 0])
        manifest.append(dict(
            file=fname,
            path=str(top_path),
            sha256=sha(out_path),
            mean_flow=float(arr.mean()),
            q90_flow=float(np.quantile(arr, 0.9)),
        ))
        print('EXPORTED', fname, 'sha256=', sha(out_path)[:16], 'mean=', round(arr.mean(), 1), 'q90=', round(np.quantile(arr, 0.9), 1), flush=True)

    pd.DataFrame(outer_rows).to_csv(OUT / 'outer_3window_metrics.csv', index=False)
    write(OUT / 'evaluation.json', dict(
        outer_3window_metrics=outer_rows,
        outer_3window_comparisons=outer_comps,
        all_5window_comparisons=all5_comps,
        exports=manifest,
        automatic_submission=False,
    ))
    print('=== CELL 30 R83 OUTER 3 WINDOWS (861, 1150, 1439) ===')
    print(pd.DataFrame(outer_rows).to_string(index=False))
    print(pd.DataFrame(outer_comps).to_string(index=False))
    print('=== CELL 30 R83 ALL 5 WINDOWS (336, 625, 861, 1150, 1439) ===')
    print(pd.DataFrame(all5_comps).to_string(index=False))


if __name__ == '__main__':
    run()
