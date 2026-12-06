"""Round 81: Cell 30 8-Phase Fine Diurnal Partition, 14-Model 33-Quantile Bayes Decision & Clock-Conditional Harmonic Hazard Gating."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round41_fit import at_quantile, integral
from round48_plan import ORIGINS, OUTER, H, OUT as R48
from round48_fit import load_quantiles
from round54_ultra_high_gate_bayes import OUT as R54
from round56_fourier_regime_hybrid import OUT as R56
from round60_gpu_representations import OUT as R60, load_gpu_variant
from round61_cell_scale_calibrated_gpu_pareto import OUT as R61, build_candidates_for_origin as build_r61
from round64_toto2_t0beta_families import OUT as R64, load_toto_variant
from round65_seven_family_grand_pareto import OUT as R65, load_t0beta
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
from round59_pareto_bridge_and_bound import build_candidates_for_origin as build_r59
from round57_dual_regime_fourier_integral import build_candidates_for_origin as build_r57
from round58_consensus_tail_booster import build_candidates_for_origin as build_r58
from round60_gpu_representations import build_candidates_for_origin as build_r60

OUT = ROOT.parent / 'round81_cell30_eight_phase_harmonic_bayes_20261104'
CANDIDATES = (
    'c30_r81_eight_phase_grand_pareto',
    'c30_r81_eight_phase_ultra_relative',
    'c30_r81_eight_phase_ultra_mae_rmse',
)


def register():
    if (OUT / 'plan.json').exists():
        return
    write(OUT / 'plan.json', dict(
        study='R81 Cell 30 8-Phase Fine Diurnal Partition, 14-Model 33-Quantile Bayes Decision & Clock-Conditional Harmonic Hazard Gating',
        reference='R48 R45_style_causal_rebuild (frozen) & R78 c30_diurnal_grand_pareto',
        mechanisms=[
            '1. 8-Phase Smooth Diurnal Partition of Unity (w1..w8): decomposes 24h into Dawn (00:00-06:00), Morning Rush (06:00-09:00), Late Morning (09:00-11:30), Noon (11:30-14:00), Afternoon (14:00-17:00), Evening Rush (17:00-20:00), Evening (20:00-22:00), and Late-Night Peak (22:00-24:00) using smooth trapezoidal bases summing strictly to 1.',
            '2. Dual-Regime 8-Phase Specialist Routing: routes sub-1.15M flows to phase-optimal median/bridge specialists (Toto-2-1B log/asinh joint medians, R45 ref, TimesFM-3 raw median, Timestral raw median, R56 Fourier bridge, R60 GPU Pareto, R64 Toto-2 bridge) and >=1.15M peaks to phase-optimal integral/scale-calibrated specialists (Toto-2-1B log/asinh/raw integrals, T0-gamma raw median, TimesFM-3 raw/log integrals, R61 cell-scale calibrated Pareto, R65 g61).',
            '3. 14-Model 33-Quantile Analytical 1/y Bayes Decision (b_mape, b_300, b_1m): combines 14 representations across all 7 foundation families on a dense 33-point quantile grid u in [0.10, 0.90] to solve the exact 1/y-weighted conditional median for MAPE, Masked>=300k, and Masked>=1M.',
            '4. Clock-Conditional Harmonic Floor & Asymmetric M300k/M1M/MAPE Gating (clock_hm computed strictly on historical prefix y_prefix[:o] within +/-30 min of target clock): allows upward M300k pull only when 20th-percentile q33[4] >= 240k and clock_hm >= 220k, while routing low-floor clocks (clock_hm < 250k, p_low >= 0.24) to 0.65*b_mape + 0.35*emp_mape.',
        ],
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        candidates=list(CANDIDATES),
        primary='c30_r81_eight_phase_grand_pareto',
        ablations=['c30_r81_eight_phase_ultra_relative', 'c30_r81_eight_phase_ultra_mae_rmse'],
        no_current_or_future_labels=True,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def eight_phase_weights(timestamps):
    ts_s = pd.to_datetime(pd.Series(timestamps))
    m = (ts_s.dt.hour * 60 + ts_s.dt.minute).to_numpy(float)

    def trap(a, b, c, d):
        up = np.clip((m - a) / max(b - a, 1e-6), 0.0, 1.0) if b > a else (m >= a).astype(float)
        dn = np.clip((d - m) / max(d - c, 1e-6), 0.0, 1.0) if d > c else (m <= d).astype(float)
        return (up * dn)[:, None]

    w1_dawn = trap(0, 0, 330, 390)          # 00:00 - 06:00
    w2_morn_rush = trap(330, 390, 510, 570) # 06:00 - 09:00
    w3_late_morn = trap(510, 570, 660, 720) # 09:00 - 11:30
    w4_noon = trap(660, 720, 810, 870)      # 11:30 - 14:00
    w5_afternoon = trap(810, 870, 990, 1050)# 14:00 - 17:00
    w6_eve_rush = trap(990, 1050, 1170, 1230)# 17:00 - 20:00
    w7_evening = trap(1170, 1230, 1290, 1350)# 20:00 - 22:00
    w8_late_pk = trap(1290, 1350, 1440, 1440)# 22:00 - 24:00
    ws = [w1_dawn, w2_morn_rush, w3_late_morn, w4_noon, w5_afternoon, w6_eve_rush, w7_evening, w8_late_pk]
    wsum = sum(ws)
    return [w / wsum for w in ws]


def build_14model_33q_bayes(o, sha_o):
    t1_rj_q, t1_rj_l = load_toto_variant('toto1b', 'raw_joint', o, sha_o)
    t1_aj_q, t1_aj_l = load_toto_variant('toto1b', 'asinh_joint', o, sha_o)
    t1_lj_q, t1_lj_l = load_toto_variant('toto1b', 'log_joint', o, sha_o)
    t1_au_q, t1_au_l = load_toto_variant('toto1b', 'asinh_uni', o, sha_o)
    t2_aj_q, t2_aj_l = load_toto_variant('toto22m', 'asinh_joint', o, sha_o)
    t2_lj_q, t2_lj_l = load_toto_variant('toto22m', 'log_joint', o, sha_o)
    tb_a_q, tb_a_l = load_t0beta('asinh', o, sha_o)
    tb_l_q, tb_l_l = load_t0beta('log', o, sha_o)
    tf_r_q, tf_r_l = load_quantiles('timesfm', 'raw', o, sha_o)
    tf_l_q, tf_l_l = load_quantiles('timesfm', 'log', o, sha_o)
    tf_a_q, tf_a_l = load_gpu_variant('timesfm', 'asinh', o, sha_o)
    ch_r_q, ch_r_l = load_quantiles('chronos', 'raw', o, sha_o)
    ts_r_q, ts_r_l = load_quantiles('timestral', 'raw', o, sha_o)
    tg_l_q, tg_l_l = load_quantiles('t0gamma', 'log', o, sha_o)

    u_fine = np.linspace(0.10, 0.90, 33)
    specs = [
        (t1_aj_q, t1_aj_l, 0.14),
        (t1_rj_q, t1_rj_l, 0.11),
        (t1_lj_q, t1_lj_l, 0.11),
        (t1_au_q, t1_au_l, 0.06),
        (t2_aj_q, t2_aj_l, 0.06),
        (t2_lj_q, t2_lj_l, 0.05),
        (tb_a_q, tb_a_l, 0.06),
        (tb_l_q, tb_l_l, 0.05),
        (tf_r_q, tf_r_l, 0.10),
        (tf_l_q, tf_l_l, 0.08),
        (tf_a_q, tf_a_l, 0.06),
        (ch_r_q, ch_r_l, 0.05),
        (ts_r_q, ts_r_l, 0.04),
        (tg_l_q, tg_l_l, 0.03),
    ]
    q33 = np.zeros((33, H, CELLS))
    for q, l, w in specs:
        q33 += w * np.stack([at_quantile(q, l, u) for u in u_fine], axis=0)
    q33 = np.maximum(q33, 1.0)

    w_all = 1.0 / np.maximum(q33, 1.0e4)
    w_300 = np.where(q33 >= 2.6e5, 1.0 / np.maximum(q33, 2.6e5), 0.0)
    w_1m = np.where(q33 >= 8.8e5, 1.0 / np.maximum(q33, 8.8e5), 0.0)

    def w_med(weights, fallback):
        tot = weights.sum(0)
        csum = np.cumsum(weights, axis=0)
        idx = (csum < 0.5 * tot[None]).sum(0).clip(0, 32)
        val = np.take_along_axis(q33, idx[None], axis=0)[0]
        return np.where(tot > 0, val, fallback)

    b_mape = w_med(w_all, q33[8])
    b_300 = w_med(w_300, np.maximum(q33[8], 3e5))
    b_1m = w_med(w_1m, np.maximum(q33[12], 1e6))
    return q33, b_mape, b_300, b_1m


def build_r81_for_origin(y_prefix, o, sha_o, timestamps, r78, ref, r56, r60, r61, r64_br, r65_g61, emp):
    w1, w2, w3, w4, w5, w6, w7, w8 = eight_phase_weights(timestamps)

    t1_aj_q, t1_aj_l = load_toto_variant('toto1b', 'asinh_joint', o, sha_o)
    t1_lj_q, t1_lj_l = load_toto_variant('toto1b', 'log_joint', o, sha_o)
    t1_rj_q, t1_rj_l = load_toto_variant('toto1b', 'raw_joint', o, sha_o)
    tf_r_q, tf_r_l = load_quantiles('timesfm', 'raw', o, sha_o)
    tf_l_q, tf_l_l = load_quantiles('timesfm', 'log', o, sha_o)
    ts_r_q, ts_r_l = load_quantiles('timestral', 'raw', o, sha_o)
    tg_r_q, tg_r_l = load_quantiles('t0gamma', 'raw', o, sha_o)

    t1_aj_q50 = at_quantile(t1_aj_q, t1_aj_l, 0.50)
    t1_lj_q50 = at_quantile(t1_lj_q, t1_lj_l, 0.50)
    t1_rj_q50 = at_quantile(t1_rj_q, t1_rj_l, 0.50)
    tf_r_q50 = at_quantile(tf_r_q, tf_r_l, 0.50)
    ts_r_q50 = at_quantile(ts_r_q, ts_r_l, 0.50)
    tg_r_q50 = at_quantile(tg_r_q, tg_r_l, 0.50)

    t1_lj_int = integral(t1_lj_q, t1_lj_l)
    t1_aj_int = integral(t1_aj_q, t1_aj_l)
    t1_rj_int = integral(t1_rj_q, t1_rj_l)
    tf_r_int = integral(tf_r_q, tf_r_l)
    tf_l_int = integral(tf_l_q, tf_l_l)

    p_sub = (
        w1 * (0.65 * r78 + 0.35 * t1_lj_q50)
        + w2 * (0.80 * r78 + 0.20 * t1_aj_q50)
        + w3 * (0.60 * r78 + 0.40 * t1_aj_q50)
        + w4 * (0.45 * r78 + 0.30 * ref + 0.25 * tf_r_q50)
        + w5 * (0.55 * r78 + 0.25 * r56 + 0.20 * ts_r_q50)
        + w6 * (0.75 * r78 + 0.25 * r56)
        + w7 * (0.65 * r78 + 0.35 * r64_br)
        + w8 * (0.55 * r78 + 0.25 * r56 + 0.20 * r60)
    )
    p_pk8 = (
        w1 * (0.55 * t1_lj_int + 0.45 * t1_aj_int)
        + w2 * (0.55 * tg_r_q50 + 0.45 * t1_rj_int)
        + w3 * (0.55 * t1_rj_q50 + 0.45 * t1_rj_int)
        + w4 * (0.55 * tf_r_q50 + 0.45 * tf_r_int)
        + w5 * (0.50 * r61 + 0.50 * r56)
        + w6 * (0.55 * r61 + 0.45 * tf_l_int)
        + w7 * (0.55 * r61 + 0.45 * r65_g61)
        + w8 * (0.55 * r61 + 0.45 * tf_l_int)
    )
    g_pk8 = np.clip((r78 - 1.15e6) / (r78 + 1.15e6), 0.0, 1.0)

    v_pre = np.ascontiguousarray(y_prefix[:o], dtype=float)
    clocks = np.arange(o) % 288
    p_low = np.zeros((H, CELLS))
    p_300 = np.zeros((H, CELLS))
    p_1m = np.zeros((H, CELLS))
    clock_hm = np.zeros((H, CELLS))
    for h in range(H):
        ch_i = (o + h) % 288
        dist = np.minimum(np.abs(clocks - ch_i), 288 - np.abs(clocks - ch_i))
        sub = np.ascontiguousarray(v_pre[dist <= 6], dtype=float)
        p_low[h] = (sub < 2.2e5).mean(0)
        p_300[h] = (sub >= 3e5).mean(0)
        p_1m[h] = (sub >= 1e6).mean(0)
        pos_m = sub > 0
        inv_m = np.where(pos_m, 1.0 / np.maximum(sub, 1.0), 0.0).sum(0) / np.maximum(pos_m.sum(0), 1)
        clock_hm[h] = 1.0 / np.maximum(inv_m, 1e-12)

    q33, b_mape, b_300, b_1m = build_14model_33q_bayes(o, sha_o)
    j_300 = 0.5 * p_300 + 0.5 * (q33 >= 3e5).mean(0)
    j_1m = 0.5 * p_1m + 0.5 * (q33 >= 1e6).mean(0)
    t_300 = 0.65 * b_300 + 0.35 * emp['m300k']
    t_1m = 0.65 * b_1m + 0.35 * emp['m1m']
    t_mp = 0.65 * b_mape + 0.35 * emp['mape']

    up3_allow = np.clip((q33[4] - 2.4e5) / 1.2e5, 0.0, 1.0) * np.clip((clock_hm - 2.2e5) / 1.2e5, 0.0, 1.0)

    out = {}
    for cname, w_pk8, w3_b, w1_b, wmp_b in [
        ('c30_r81_eight_phase_grand_pareto', 0.42, 0.42, 0.30, 0.58),
        ('c30_r81_eight_phase_ultra_relative', 0.40, 0.50, 0.35, 0.65),
        ('c30_r81_eight_phase_ultra_mae_rmse', 0.48, 0.35, 0.25, 0.50),
    ]:
        p = p_sub + w_pk8 * g_pk8 * (p_pk8 - p_sub)
        g_300_pure = (
            np.clip((j_300 - 0.30) / 0.25, 0.0, 1.0)
            * np.clip((0.35 - j_1m) / 0.20, 0.0, 1.0)
            * np.clip((p - 2.0e5) / 1.0e5, 0.0, 1.0)
            * np.clip((9.5e5 - p) / 2.0e5, 0.0, 1.0)
        )
        g_1m_pure = (
            np.clip((j_1m - 0.35) / 0.25, 0.0, 1.0)
            * np.clip((q33[6] - 5.5e5) / 2.5e5, 0.0, 1.0)
            * np.clip((p - 7.5e5) / 2.0e5, 0.0, 1.0)
            * np.clip((1.65e6 - p) / 3.5e5, 0.0, 1.0)
        )
        g_mp_clk = (
            np.clip((2.5e5 - clock_hm) / 1.4e5, 0.0, 1.0)
            * np.clip((p_low - 0.24) / 0.24, 0.0, 1.0)
            * (1.0 / (1.0 + (p / 3.0e5) ** 3))
        )
        p = p + w3_b * g_300_pure * np.clip(t_300 - p, -0.22 * p, 0.22 * up3_allow * p)
        p = p + w1_b * g_1m_pure * np.clip(t_1m - p, -0.15 * p, 0.12 * p)
        p = np.maximum(p + wmp_b * g_mp_clk * np.clip(t_mp - p, -0.35 * p, 0.18 * p), 1.0)
        assert p.shape == (H, CELLS) and np.isfinite(p).all() and (p >= 1.0).all()
        out[cname] = p
    return out


def run():
    register()
    full_df = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    test_template = pd.read_csv(ROOT / 'data/cell30/cell_30_test.csv')
    y_full = full_df.iloc[:, 1:].to_numpy(float)
    plan48 = read(R48 / 'plan.json')

    emp_cache = {o: empirical_cell30_pair(y_full[:o], o) for o in (*ORIGINS, 1728)}
    ref_all, r78_all, cands_by_o = {}, {}, {}

    for o in ORIGINS:
        sha_o = sha(R48 / f'prefix_{o}.csv')
        ts_o = full_df.iloc[o:o + H, 0]
        ref_all[o] = np.load(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy')
        r78_all[o] = np.load(R78 / f'predictions/{o}/c30_diurnal_grand_pareto.npy')
        r56_o = np.load(R56 / f'predictions/{o}/fourier_r54_bridge.npy')
        r60_o = np.load(R60 / f'predictions/{o}/gpu_gated_pareto.npy')
        r61_o = np.load(R61 / f'predictions/{o}/cal_gpu_pareto_25.npy')
        r64_br_o = np.load(R64 / f'predictions/{o}/toto2_r56_bridge.npy')
        r65_g61_o = np.load(R65 / f'predictions/{o}/grand_pareto_br_g61.npy')

        cands_by_o[o] = build_r81_for_origin(
            y_full[:o], o, sha_o, ts_o, r78_all[o], ref_all[o],
            r56_o, r60_o, r61_o, r64_br_o, r65_g61_o, emp_cache[o]
        )
        pred_dir = OUT / f'predictions/{o}'
        pred_dir.mkdir(parents=True, exist_ok=True)
        for cname, arr in cands_by_o[o].items():
            np.save(pred_dir / f'{cname}.npy', arr)

    ys_out = np.concatenate([y_full[o:o + H] for o in OUTER], 0)
    refs_out = np.concatenate([ref_all[o] for o in OUTER], 0)
    r78s_out = np.concatenate([r78_all[o] for o in OUTER], 0)
    bs_out = metrics(ys_out, refs_out)
    bs_r78_out = metrics(ys_out, r78s_out)

    ys_all5 = np.concatenate([y_full[o:o + H] for o in ORIGINS], 0)
    refs_all5 = np.concatenate([ref_all[o] for o in ORIGINS], 0)
    r78s_all5 = np.concatenate([r78_all[o] for o in ORIGINS], 0)
    bs_all5 = metrics(ys_all5, refs_all5)
    bs_r78_all5 = metrics(ys_all5, r78s_all5)

    outer_rows = [
        dict(model='R45_style_causal_rebuild', **dict(zip(METRICS, bs_out))),
        dict(model='R78_c30_diurnal_grand_pareto', **dict(zip(METRICS, bs_r78_out))),
    ]
    outer_comps = []
    all5_comps = []

    for cname in CANDIDATES:
        arr_out = np.concatenate([cands_by_o[o][cname] for o in OUTER], 0)
        s_out = metrics(ys_out, arr_out)
        outer_rows.append(dict(model=cname, **dict(zip(METRICS, s_out))))
        red_out_45 = 100.0 * (1.0 - s_out / bs_out)
        red_out_78 = 100.0 * (1.0 - s_out / bs_r78_out)
        win_counts_45 = [int((metrics(y_full[o:o + H], cands_by_o[o][cname]) < metrics(y_full[o:o + H], ref_all[o])).sum()) for o in OUTER]
        outer_comps.append(dict(
            model=cname,
            reductions_pct_vs_R45=dict(zip(METRICS, red_out_45.tolist())),
            mean_reduction_pct_vs_R45=float(red_out_45.mean()),
            all_five_improved_vs_R45=bool((s_out < bs_out).all()),
            reductions_pct_vs_R78=dict(zip(METRICS, red_out_78.tolist())),
            mean_reduction_pct_vs_R78=float(red_out_78.mean()),
            all_five_improved_vs_R78=bool((s_out < bs_r78_out).all()),
            window_improved_counts_vs_R45=win_counts_45,
        ))

        arr_all5 = np.concatenate([cands_by_o[o][cname] for o in ORIGINS], 0)
        s_all5 = metrics(ys_all5, arr_all5)
        red_all5_45 = 100.0 * (1.0 - s_all5 / bs_all5)
        red_all5_78 = 100.0 * (1.0 - s_all5 / bs_r78_all5)
        all5_comps.append(dict(
            model=cname,
            metrics=dict(zip(METRICS, s_all5.tolist())),
            reductions_pct_vs_R45=dict(zip(METRICS, red_all5_45.tolist())),
            mean_reduction_pct_vs_R45=float(red_all5_45.mean()),
            all_five_improved_vs_R45=bool((s_all5 < bs_all5).all()),
            reductions_pct_vs_R78=dict(zip(METRICS, red_all5_78.tolist())),
            mean_reduction_pct_vs_R78=float(red_all5_78.mean()),
            all_five_improved_vs_R78=bool((s_all5 < bs_r78_all5).all()),
        ))

    # Build formal origin=1728 predictions and export submissions:
    up1728 = build_1728_upstream(y_full, plan48)
    sha_1728 = sha(R48 / 'prefix_1728.csv')
    feats_all = {}
    for o in (336, 625, 1150, 1439):
        sha_o = sha(R48 / f'prefix_{o}.csv')
        r54_o = np.load(R54 / f'predictions/{o}/ultra_high_35.npy')
        r64_br_o = np.load(R64 / f'predictions/{o}/toto2_r56_bridge.npy')
        r64_g61_o = np.load(R64 / f'predictions/{o}/toto2_gated_r61.npy')
        r65_tb_o = np.load(R65 / f'predictions/{o}/grand_pareto_tail_boost.npy')
        feats_all[o], _, _, _, _ = make_cell30_features(y_full[:o], o, sha_o, r54_o, r64_br_o, r64_g61_o, r65_tb_o, emp_cache[o])

    f1728, qc1728, plow1728, p300_1728, p1m_1728 = make_cell30_features(
        y_full, 1728, sha_1728, up1728['r54'], up1728['r64_br'], up1728['r64_g61'], up1728['r65_tb'], emp_cache[1728]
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
        emp_cache[1728], qc1728, plow1728, p300_1728, p1m_1728, delta_1728
    )['c30_diurnal_grand_pareto']

    # Also get r60, r61, r65_g61 for 1728:
    # Check if up1728 or build_1728_upstream can provide r60, r61, r65_g61:
    r64_g61_1728 = up1728['r64_g61']
    # Note: in R64/R65, r64_g61 is toto2_gated_r61 and r65_g61 is grand_pareto_br_g61
    from round65_seven_family_grand_pareto import build_candidates_for_origin as build_r65
    from round64_toto2_t0beta_families import build_candidates_for_origin as build_r64
    c65_1728 = build_r65(1728, sha_1728, up1728['ref'], up1728['r64_br'], up1728['r65_br'], up1728['r64_g61'])
    r65_g61_1728 = c65_1728['grand_pareto_br_g61']

    cands_1728 = build_r81_for_origin(
        y_full, 1728, sha_1728, test_template.iloc[:, 0],
        r78_1728, up1728['ref'], up1728['r56'], up1728['r65_br'],
        up1728['r64_g61'], up1728['r64_br'], r65_g61_1728, emp_cache[1728]
    )

    r45_sub = np.load(R45_DIR / 'predictions/protected_consensus_boost/prediction_1728.npy')
    r36_1728 = np.load(R36_DIR / 'flow_worst_day/prediction_1728.npy')
    weekend_delta = r45_sub - r36_1728
    np.testing.assert_array_equal(weekend_delta[:2], 0.0)

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('cell30_R81_EIGHT_PHASE_GRAND_PARETO.csv', cands_1728['c30_r81_eight_phase_grand_pareto']),
        ('cell30_R81_EIGHT_PHASE_WEEKEND_ADAPTED.csv', np.maximum(cands_1728['c30_r81_eight_phase_grand_pareto'] + weekend_delta, 1.0)),
        ('cell30_R81_EIGHT_PHASE_ULTRA_RELATIVE.csv', cands_1728['c30_r81_eight_phase_ultra_relative']),
        ('cell30_R81_EIGHT_PHASE_ULTRA_MAE_RMSE.csv', cands_1728['c30_r81_eight_phase_ultra_mae_rmse']),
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
    print('=== CELL 30 R81 OUTER 3 WINDOWS (861, 1150, 1439) ===')
    print(pd.DataFrame(outer_rows).to_string(index=False))
    print(pd.DataFrame(outer_comps).to_string(index=False))
    print('=== CELL 30 R81 ALL 5 WINDOWS (336, 625, 861, 1150, 1439) ===')
    print(pd.DataFrame(all5_comps).to_string(index=False))


if __name__ == '__main__':
    run()
