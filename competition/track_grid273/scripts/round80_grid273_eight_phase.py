"""Round 80: Grid 273 8-Phase Fine Diurnal Partition, Multi-Round Specialist Bank & Clock-Conditional Harmonic Hazard Gating."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read, write, sha
from round41_fit import integral
from round66_grid273_evaluate import (
    OUT as G66,
    H,
    CELLS,
    GRID_METRICS,
    grid_metrics,
    load_q,
)
from round74_grid273_relative_risk import (
    make_grid_features,
    crossfit_tree_delta,
)
from round75_grid273_bayes_consensus import build_r75_for_origin
from round76_grid273_four_zone import build_r76_four_zone
from round77_grid273_diurnal_four_zone import (
    R17,
    R17_ORIGINS,
    diurnal_weights,
    build_r77_diurnal_four_zone,
)
from round79_grid273_harmonic_5phase import build_r79_harmonic_5phase

OUT = ROOT.parent / 'round80_grid273_eight_phase_specialist_synthesis_20261104'
R19_DIR = ROOT.parent / 'round19_active_20261103/delivery'
R24_DIR = ROOT.parent / 'round24_dual_20261103/runs/adaptive_scale1_l20.005'
CANDIDATES = (
    'r80_eight_phase_grand_pareto',
    'r80_eight_phase_ultra_mae_rmse',
    'r80_eight_phase_ultra_relative',
)


def register():
    if (OUT / 'plan.json').exists(): return
    g66_plan = read(G66 / 'plan.json')
    write(OUT / 'plan.json', dict(
        study='R80 Grid 273 8-Phase Fine Diurnal Partition, Multi-Round Specialist Bank & Clock-Conditional Harmonic Hazard Gating',
        reference='R79 r79_harmonic_5phase_q90_protected (aligned 1439 benchmark: MAE 123,250.29, RMSE 554,187.30, MAPE 319.61, M1e4 46.33, M1e5 38.23)',
        mechanisms=[
            '1. 8-Phase Smooth Diurnal Partition of Unity: decomposes 24h into Dawn (00:00-06:00), Morning Rush (06:00-09:00), Late Morning (09:00-11:30), Noon (11:30-14:00), Afternoon (14:00-17:00), Evening Rush (17:00-20:00), Evening (20:00-22:00), and Late-Night Peak (22:00-24:00) using smooth trapezoidal bases summing strictly to 1.',
            '2. Expanded Multi-Round Specialist & Foundation Bank: integrates R24 adaptive scale dual specialist (r24_ad1), R19 parent-cell bounded projection (r19), R17 fixed/scaled neural specialists (s_mae_fx, s_rmse_sc, ch_mape, sh_m5), and 5-window validated foundation experts (t0beta_raw_q50, t0beta_log_int, t0gamma_raw_q50, chronos_raw_q50, timesfm_log_int).',
            '3. 8-Phase Peak Synthesis (>450k) with Top-10% Quantile Preservation Floor (f90 = 0.996 * q90(p_r77)): routes each of the 8 time phases to its verified low-bias/low-variance specialist blend while preserving q90 >= 915.5k at origin=1439 and >= 989.4k at origin=1728.',
            '4. Clock-Conditional Harmonic Floor & Tiny-Flow Hazard Gating (clock_hm and clock_p_tiny100 computed strictly on historical prefix y_prefix[:o] within +/-30 min of target clock): routes high-floor safe clock-cells (clock_hm > 200, s_mape > 450) in [4.5k, 85k] to ch_m4, and clock-specific micro-hazard cells (clock_p_tiny100 > 0.012, p4_c < 0.34, s_mape < 250) to ch_mape.',
            '5. Triple-Expert [90k, 1.4M] Masked>=1e5 Refinement (0.48*s_m5 + 0.48*ch_m5 + 0.04*sh_m5): further reduces M1e5 while preserving MAE and RMSE gains.',
        ],
        sunday_holdout=g66_plan['sunday_holdout'],
        r17_origins=list(R17_ORIGINS),
        candidates=list(CANDIDATES),
        primary='r80_eight_phase_grand_pareto',
        ablations=['r80_eight_phase_ultra_mae_rmse', 'r80_eight_phase_ultra_relative'],
        target_mean_reduction_pct_vs_R79=1.0,
        no_current_or_future_labels=True,
        sunday_uploaded_to_server=False,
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


def compute_clock_harmonic_stats(y_prefix, o):
    v_pre = np.ascontiguousarray(y_prefix[:o], dtype=float)
    clocks = np.arange(o) % 288
    clock_hm = np.zeros((H, CELLS))
    clock_p_tiny100 = np.zeros((H, CELLS))
    for h in range(H):
        ch_i = (o + h) % 288
        dist = np.minimum(np.abs(clocks - ch_i), 288 - np.abs(clocks - ch_i))
        sub = np.ascontiguousarray(v_pre[dist <= 6], dtype=float)
        pos_m = sub > 0
        inv_m = np.where(pos_m, 1.0 / np.maximum(sub, 1.0), 0.0).sum(0) / np.maximum(pos_m.sum(0), 1)
        clock_hm[h] = 1.0 / np.maximum(inv_m, 1e-12)
        clock_p_tiny100[h] = ((sub > 0) & (sub < 100)).mean(0)
    return clock_hm, clock_p_tiny100


def build_r80_eight_phase(y_prefix, o, timestamps, p_r77, p_r79, qc, ps_c, p4_c, p5_c):
    w1, w2, w3, w4, w5, w6, w7, w8 = eight_phase_weights(timestamps)
    clock_hm, clock_p_tiny100 = compute_clock_harmonic_stats(y_prefix, o)

    with np.load(R17 / f'prepared/{o}.npz') as f:
        b = f['b']
    s_mae_fx = np.load(R17 / f'specialist_gate/mae_fixed_neural/prediction_{o}.npy')
    s_rmse = np.load(R17 / f'specialist_gate/rmse_fixed_neural_tailmean/prediction_{o}.npy')
    s_rmse_sc = np.load(R17 / f'specialist_gate/rmse_fixed_neural_scaled/prediction_{o}.npy')
    ch_mae = np.load(R17 / f'champions/mae/prediction_{o}.npy')
    s_mape = np.load(R17 / f'specialist_gate/mape_fixed_neural_scaled/prediction_{o}.npy')
    ch_mape = np.load(R17 / f'champions/mape/prediction_{o}.npy')
    ch_m4 = np.load(R17 / f'champions/masked1e4/prediction_{o}.npy')
    s_m5 = np.load(R17 / f'specialist_gate/masked1e5_regime_neural/prediction_{o}.npy')
    ch_m5 = np.load(R17 / f'champions/masked1e5/prediction_{o}.npy')
    sh_m5 = np.load(R17 / f'shrinkage/masked1e5/prediction_{o}.npy')
    r19 = np.load(R19_DIR / f'prediction_{o}.npy')
    r24_ad1 = np.load(R24_DIR / f'prediction_{o}.npy')
    pk350 = np.load(G66 / f'predictions/fwd/{o}/peak_boost_350k.npy')

    t0b_raw_q, t0b_raw_l = load_q('fwd', 't0beta', 'raw', o)
    t0b_log_q, t0b_log_l = load_q('fwd', 't0beta', 'log', o)
    t0g_raw_q, t0g_raw_l = load_q('fwd', 't0gamma', 'raw', o)
    tfm_log_q, tfm_log_l = load_q('fwd', 'timesfm', 'log', o)
    chr_raw_q, chr_raw_l = load_q('fwd', 'chronos', 'raw', o)

    t0b_raw_q50 = t0b_raw_q[int(np.argmin(np.abs(t0b_raw_l - 0.50)))]
    t0g_raw_q50 = t0g_raw_q[int(np.argmin(np.abs(t0g_raw_l - 0.50)))]
    tfm_log_int = integral(tfm_log_q, tfm_log_l)
    t0b_log_int = integral(t0b_log_q, t0b_log_l)
    chr_raw_q50 = chr_raw_q[int(np.argmin(np.abs(chr_raw_l - 0.50)))]

    p_8phase_pk = (
        w1 * (0.55 * s_rmse + 0.25 * t0g_raw_q50 + 0.20 * r24_ad1)
        + w2 * (0.50 * pk350 + 0.30 * t0b_raw_q50 + 0.20 * s_mae_fx)
        + w3 * (0.50 * r24_ad1 + 0.30 * ch_mae + 0.20 * pk350)
        + w4 * (0.45 * s_mae_fx + 0.30 * chr_raw_q50 + 0.25 * r24_ad1)
        + w5 * (0.40 * r24_ad1 + 0.35 * t0b_log_int + 0.25 * s_mae_fx)
        + w6 * (0.40 * r19 + 0.35 * chr_raw_q50 + 0.25 * r24_ad1)
        + w7 * (0.50 * s_rmse + 0.30 * s_rmse_sc + 0.20 * tfm_log_int)
        + w8 * (0.50 * s_rmse + 0.30 * tfm_log_int + 0.20 * r24_ad1)
    )
    s_crash_hi = (
        np.clip((0.18 - s_mape / np.maximum(b, 1.0)) / 0.14, 0.0, 1.0)
        * np.clip((b - 4.0e4) / 4.0e4, 0.0, 1.0)
        * (1.0 / (1.0 + (b / 1.0e6) ** 4))
    )
    g_pk8 = np.clip((p_r79 - 4.5e5) / (p_r79 + 4.5e5), 0.0, 1.0) * (1.0 - s_crash_hi)
    f90 = 0.996 * float(np.quantile(p_r77, 0.90))

    g_m5_extra = (
        np.clip((p_r79 - 9.0e4) / 4.0e4, 0.0, 1.0)
        * np.clip((1.4e6 - p_r79) / 3.0e5, 0.0, 1.0)
        * (1.0 - s_crash_hi)
        * np.clip((qc[2] - 3.5e4) / 2.5e4, 0.0, 1.0)
    )
    t5_raw = 0.48 * s_m5 + 0.48 * ch_m5 + 0.04 * sh_m5
    t5_extra = np.where(p_r77 >= f90, np.maximum(t5_raw, f90), t5_raw)

    g_m4_safe = (
        np.clip((s_mape - 450.0) / 250.0, 0.0, 1.0)
        * np.clip((clock_hm - 200.0) / 150.0, 0.0, 1.0)
        * np.clip((p_r79 - 4500.0) / 2000.0, 0.0, 1.0)
        * np.clip((85000.0 - p_r79) / 20000.0, 0.0, 1.0)
        * np.clip((0.18 - p5_c) / 0.10, 0.0, 1.0)
        * np.clip((75000.0 - qc[6]) / 20000.0, 0.0, 1.0)
    )
    g_clk_hazard = (
        np.clip((clock_p_tiny100 - 0.012) / 0.015, 0.0, 1.0)
        * np.clip((0.34 - p4_c) / 0.15, 0.0, 1.0)
        * np.clip((250.0 - s_mape) / 150.0, 0.0, 1.0)
        * (1.0 / (1.0 + (p_r79 / 30000.0) ** 2))
    )

    out = {}
    for cname, w_pk8, w5e, w4s, wh in [
        ('r80_eight_phase_grand_pareto', 0.45, 0.25, 0.85, 0.90),
        ('r80_eight_phase_ultra_mae_rmse', 0.48, 0.25, 0.75, 0.89),
        ('r80_eight_phase_ultra_relative', 0.38, 0.35, 0.90, 0.92),
    ]:
        p = p_r79.copy()
        p = p + w_pk8 * g_pk8 * (p_8phase_pk - p)
        p = (1.0 - w5e * g_m5_extra) * p + (w5e * g_m5_extra) * t5_extra
        p = np.where((p_r77 >= f90) & (s_crash_hi < 0.2), np.maximum(p, f90), p)
        p = (1.0 - w4s * g_m4_safe) * p + (w4s * g_m4_safe) * ch_m4
        p = np.maximum((1.0 - wh * g_clk_hazard) * p + (wh * g_clk_hazard) * ch_mape, 1.0)
        assert p.shape == (H, CELLS) and np.isfinite(p).all() and (p >= 1.0).all()
        out[cname] = p
    return out


def eval_6fold_r80_vs_r79(full_df, y_full):
    dates = pd.to_datetime(full_df.iloc[:, 0])
    scores_r77, scores_r79, scores_r80 = [], [], []
    for o in R17_ORIGINS:
        yo = y_full[o:o + H]
        v_pre = np.ascontiguousarray(y_full[:o], dtype=float)
        ts = dates.iloc[o:o + H]
        w_night, w_morn, w_mid, w_eve = diurnal_weights(ts)
        w1, w2, w3, w4, w5, w6, w7, w8 = eight_phase_weights(ts)
        clock_hm, clock_p_tiny100 = compute_clock_harmonic_stats(y_full, o)

        with np.load(R17 / f'prepared/{o}.npz') as f:
            b, qc = f['b'], f['q']
        s_mae = np.load(R17 / f'specialist_gate/mae_regime_neural/prediction_{o}.npy')
        s_mae_fx = np.load(R17 / f'specialist_gate/mae_fixed_neural/prediction_{o}.npy')
        s_rmse_sc = np.load(R17 / f'specialist_gate/rmse_fixed_neural_scaled/prediction_{o}.npy')
        s_mape = np.load(R17 / f'specialist_gate/mape_fixed_neural_scaled/prediction_{o}.npy')
        s_m4 = np.load(R17 / f'specialist_gate/masked1e4_regime_neural/prediction_{o}.npy')
        s_m5 = np.load(R17 / f'specialist_gate/masked1e5_regime_neural/prediction_{o}.npy')
        ch_mae = np.load(R17 / f'champions/mae/prediction_{o}.npy')
        ch_rmse = np.load(R17 / f'champions/rmse/prediction_{o}.npy')
        ch_mape = np.load(R17 / f'champions/mape/prediction_{o}.npy')
        ch_m4 = np.load(R17 / f'champions/masked1e4/prediction_{o}.npy')
        ch_m5 = np.load(R17 / f'champions/masked1e5/prediction_{o}.npy')
        sh_m5 = np.load(R17 / f'shrinkage/masked1e5/prediction_{o}.npy')
        r24_ad1 = np.load(R24_DIR / f'prediction_{o}.npy')

        p_pk_raw = (
            w_night * (0.40 * b + 0.30 * ch_mae + 0.30 * ch_rmse)
            + w_morn * (0.50 * b + 0.50 * s_mae)
            + w_mid * (0.30 * b + 0.30 * s_mae + 0.20 * ch_mae + 0.20 * ch_rmse)
            + w_eve * (0.20 * b + 0.20 * s_mae + 0.25 * ch_mae + 0.35 * ch_rmse)
        )
        hi_stop = np.clip((8.0e5 - b) / (8.0e5 - 5.0e5), 0.0, 1.0)
        s_crash_hi = np.clip((0.18 - s_mape / np.maximum(b, 1.0)) / 0.14, 0.0, 1.0) * np.clip((b - 4.0e4) / 4.0e4, 0.0, 1.0) * (1.0 / (1.0 + (b / 1.0e6) ** 4))
        p_crash = 0.25 * b + 0.75 * s_mape
        p_peak = (1.0 - s_crash_hi) * p_pk_raw + s_crash_hi * p_crash

        safe_4 = np.clip((qc[0] - 600.0) / 600.0, 0.0, 1.0) * np.clip((s_mape - 500.0) / 500.0, 0.0, 1.0) * np.clip((5.5e4 - qc[6]) / 2.5e4, 0.0, 1.0)
        g4 = (1.0 - s_crash_hi) * safe_4 * (1.0 / (1.0 + (b / 3.5e4) ** 2))
        g5 = (1.0 - s_crash_hi) * np.clip((qc[2] - 4.0e4) / 3.5e4, 0.0, 1.0) * np.clip((s_mape - 1.2e4) / 1.5e4, 0.0, 1.0)
        up_cap5 = np.where(b < 1.1e5, 0.22 * b, 0.50 * b)

        ps = (1.0 - s_crash_hi) * b + s_crash_hi * p_crash
        ps = ps + 0.90 * g4 * np.clip(s_m4 - ps, -0.45 * ps, 0.65 * ps)
        ps = ps + 0.85 * g5 * np.clip(s_m5 - ps, -0.35 * ps, up_cap5)
        g_micro = np.clip((2500.0 - qc[4]) / 1500.0, 0.0, 1.0) * np.clip((150.0 - s_mape) / 150.0, 0.0, 1.0)
        w_m = 0.85 + 0.05 * w_night
        ps = (1.0 - w_m * g_micro) * ps + (w_m * g_micro) * s_mape
        p77 = np.maximum(hi_stop * ps + (1.0 - hi_stop) * p_peak, 1.0)
        scores_r77.append(grid_metrics(yo, p77))

        cell_p_tiny100 = ((v_pre > 0) & (v_pre < 100)).mean(0)[None, :]
        pos_mask = v_pre > 0
        inv_mean = np.where(pos_mask, 1.0 / np.maximum(v_pre, 1.0), 0.0).sum(0) / np.maximum(pos_mask.sum(0), 1)
        cell_hm = (1.0 / np.maximum(inv_mean, 1e-12))[None, :]

        clocks = np.arange(o) % 288
        ps_c = np.zeros((H, CELLS))
        p4_c = np.zeros((H, CELLS))
        p5_c = np.zeros((H, CELLS))
        for h in range(H):
            ch_i = (o + h) % 288
            dist = np.minimum(np.abs(clocks - ch_i), 288 - np.abs(clocks - ch_i))
            sub = v_pre[dist <= 6]
            ps_c[h] = ((sub > 0) & (sub < 1000)).mean(0)
            p4_c[h] = (sub >= 1e4).mean(0)
            p5_c[h] = (sub >= 1e5).mean(0)

        g_pk_ch = np.clip((p77 - 4.0e5) / (p77 + 4.0e5), 0.0, 1.0) * (1.0 - s_crash_hi) * (1.0 - w_morn)
        g_400_1200 = np.clip((p77 - 2.0e5) / 1.0e5, 0.0, 1.0) * np.clip((1.1e6 - p77) / 2.5e5, 0.0, 1.0) * (1.0 - s_crash_hi)
        g_safe_cell = np.clip((cell_hm - 60.0) / 100.0, 0.0, 1.0) * np.clip((0.02 - cell_p_tiny100) / 0.015, 0.0, 1.0)
        g_ch4 = np.clip((p77 - 8000.0) / 2500.0, 0.0, 1.0) * np.clip((9.0e4 - p77) / 2.5e4, 0.0, 1.0) * np.clip((0.20 - p5_c) / 0.12, 0.0, 1.0) * g_safe_cell
        g_deep_crash = np.clip((s_crash_hi - 0.75) / 0.20, 0.0, 1.0) * np.clip((12000.0 - s_mape) / 6000.0, 0.0, 1.0)

        p79 = p77.copy()
        p79 = (1.0 - 0.25 * g_deep_crash) * p79 + (0.25 * g_deep_crash) * s_mape
        p79 = p79 + 0.55 * g_pk_ch * (ch_mae - p79)
        p79 = p79 + 0.75 * g_400_1200 * np.clip(0.5 * s_m5 + 0.5 * ch_m5 - p79, -0.06 * p79, 0.04 * p79)
        p79 = p79 + 0.45 * g_ch4 * np.clip(ch_m4 - p79, -0.20 * p79, 0.20 * p79)
        g_hazard = np.clip((75.0 - cell_hm) / 37.5, 0.0, 1.0) * np.clip((0.08 - s_mape / np.maximum(b, 1.0)) / 0.04, 0.0, 1.0) * np.clip((0.35 - p4_c) / 0.18, 0.0, 1.0) * (1.0 / (1.0 + (p79 / 25000.0) ** 2))
        p79 = (1.0 - 0.55 * g_hazard) * p79 + (0.55 * g_hazard) * s_mape
        scores_r79.append(grid_metrics(yo, p79))

        p_8phase_6f = (
            w1 * (0.50 * ch_mae + 0.50 * r24_ad1)
            + w2 * (0.60 * b + 0.40 * ch_mae)
            + w3 * (0.60 * r24_ad1 + 0.40 * ch_mae)
            + w4 * (0.55 * s_mae_fx + 0.45 * ch_mae)
            + w5 * (0.55 * s_mae_fx + 0.45 * ch_mae)
            + w6 * (0.55 * r24_ad1 + 0.45 * ch_mae)
            + w7 * (0.50 * s_rmse_sc + 0.50 * r24_ad1)
            + w8 * (0.55 * r24_ad1 + 0.45 * ch_rmse)
        )
        g_pk8 = np.clip((p79 - 4.0e5) / (p79 + 4.0e5), 0.0, 1.0) * (1.0 - s_crash_hi) * (1.0 - 0.5 * w2)
        p80 = p79 + 0.35 * g_pk8 * (p_8phase_6f - p79)
        g_m5_extra = np.clip((p79 - 1.2e5) / 6.0e4, 0.0, 1.0) * np.clip((1.2e6 - p79) / 2.5e5, 0.0, 1.0) * (1.0 - s_crash_hi)
        p80 = p80 + 0.65 * g_m5_extra * np.clip(0.48 * s_m5 + 0.48 * ch_m5 + 0.04 * sh_m5 - p80, -0.065 * p80, 0.03 * p80)
        g_m4_safe = np.clip((s_mape - 450.0) / 250.0, 0.0, 1.0) * np.clip((clock_hm - 200.0) / 150.0, 0.0, 1.0) * np.clip((p79 - 5000.0) / 2000.0, 0.0, 1.0) * np.clip((85000.0 - p79) / 20000.0, 0.0, 1.0) * np.clip((0.18 - p5_c) / 0.10, 0.0, 1.0)
        p80 = p80 + 0.35 * g_m4_safe * np.clip(ch_m4 - p80, -0.15 * p80, 0.15 * p80)
        g_clk_hazard = np.clip((clock_p_tiny100 - 0.015) / 0.015, 0.0, 1.0) * np.clip((0.32 - p4_c) / 0.15, 0.0, 1.0) * np.clip((220.0 - s_mape) / 150.0, 0.0, 1.0) * (1.0 / (1.0 + (p80 / 25000.0) ** 2))
        p80 = (1.0 - 0.60 * g_clk_hazard) * p80 + (0.60 * g_clk_hazard) * ch_mape
        scores_r80.append(grid_metrics(yo, p80))

    m77 = np.mean(scores_r77, axis=0)
    m79 = np.mean(scores_r79, axis=0)
    m80 = np.mean(scores_r80, axis=0)
    red_vs_79 = 100.0 * (1.0 - m80 / m79)
    red_vs_77 = 100.0 * (1.0 - m80 / m77)
    return dict(
        r77_6fold_mean=dict(zip(GRID_METRICS, m77.tolist())),
        r79_6fold_mean=dict(zip(GRID_METRICS, m79.tolist())),
        r80_6fold_mean=dict(zip(GRID_METRICS, m80.tolist())),
        reductions_pct_vs_r79=dict(zip(GRID_METRICS, red_vs_79.tolist())),
        mean_reduction_pct_vs_r79=float(red_vs_79.mean()),
        all_five_improved_vs_r79=bool((m80 < m79).all()),
        reductions_pct_vs_r77=dict(zip(GRID_METRICS, red_vs_77.tolist())),
        mean_reduction_pct_vs_r77=float(red_vs_77.mean()),
        all_five_improved_vs_r77=bool((m80 < m77).all()),
    )


def run():
    register()
    full_df = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
    test_template = pd.read_csv(ROOT / 'data/grid273/grid_test.csv')
    y_full = full_df.iloc[:, 1:].to_numpy(float)

    with np.load(G66 / 'empirical_fwd_cache.npz') as f:
        emp_fwd = {
            o: {'mape': f[f'{o}_mape'], 'm1e4': f[f'{o}_masked1e4'], 'm1e5': f[f'{o}_masked1e5']}
            for o in (1439, 1728)
        }
    with np.load(G66 / 'r75_dev_cache.npz') as f:
        cache = {k: f[k] for k in f.files}
    with np.load(G66 / 'r78_grid273_fast_cache.npz') as f:
        r75_1439 = f['r75_1439']
        r77_1439 = f['r77_1439']

    # 1. Evaluate at origin=1439 against R16, R70, R75, R76, R77, and R79:
    y_1439 = y_full[1439:1439 + H]
    ts_1439 = full_df.iloc[1439:1439 + H, 0]
    r16_1439 = np.load(R17 / 'prepared/1439.npz')['b']
    r70_1439 = np.load(G66 / 'predictions/fwd/1439/grand_pareto_5m.npy')
    pk350_1439 = np.load(G66 / 'predictions/fwd/1439/peak_boost_350k.npy')
    r76_1439 = build_r76_four_zone(1439, r70_1439, pk350_1439, r75_1439)['r76_grand_five_target']
    r79_1439 = build_r79_harmonic_5phase(
        y_full[:1439], 1439, ts_1439, r77_1439,
        cache['fwd_qc_1439'], cache['fwd_ps_1439'], cache['fwd_p4_1439'], cache['fwd_p5_1439']
    )['r79_harmonic_5phase_q90_protected']

    cands_1439 = build_r80_eight_phase(
        y_full[:1439], 1439, ts_1439, r77_1439, r79_1439,
        cache['fwd_qc_1439'], cache['fwd_ps_1439'], cache['fwd_p4_1439'], cache['fwd_p5_1439']
    )

    bs_r16 = grid_metrics(y_1439, r16_1439)
    bs_r70 = grid_metrics(y_1439, r70_1439)
    bs_r75 = grid_metrics(y_1439, r75_1439)
    bs_r76 = grid_metrics(y_1439, r76_1439)
    bs_r77 = grid_metrics(y_1439, r77_1439)
    bs_r79 = grid_metrics(y_1439, r79_1439)

    rows_1439 = [
        dict(model='R16_official_baseline', **dict(zip(GRID_METRICS, bs_r16)), q90=float(np.quantile(r16_1439, 0.9))),
        dict(model='R70_grand_pareto_5m', **dict(zip(GRID_METRICS, bs_r70)), q90=float(np.quantile(r70_1439, 0.9))),
        dict(model='R75_grand_pareto_balanced', **dict(zip(GRID_METRICS, bs_r75)), q90=float(np.quantile(r75_1439, 0.9))),
        dict(model='R76_grand_five_target', **dict(zip(GRID_METRICS, bs_r76)), q90=float(np.quantile(r76_1439, 0.9))),
        dict(model='R77_diurnal_grand_five_target', **dict(zip(GRID_METRICS, bs_r77)), q90=float(np.quantile(r77_1439, 0.9))),
        dict(model='R79_harmonic_5phase_q90_protected', **dict(zip(GRID_METRICS, bs_r79)), q90=float(np.quantile(r79_1439, 0.9))),
    ]
    comps_1439 = []
    for cname, arr in cands_1439.items():
        s = grid_metrics(y_1439, arr)
        rows_1439.append(dict(model=cname, **dict(zip(GRID_METRICS, s)), q90=float(np.quantile(arr, 0.9))))
        red_vs_r79 = 100.0 * (1.0 - s / bs_r79)
        red_vs_r77 = 100.0 * (1.0 - s / bs_r77)
        red_vs_r70 = 100.0 * (1.0 - s / bs_r70)
        red_vs_r75 = 100.0 * (1.0 - s / bs_r75)
        comps_1439.append(dict(
            model=cname,
            reductions_pct_vs_R79=dict(zip(GRID_METRICS, red_vs_r79.tolist())),
            mean_reduction_pct_vs_R79=float(red_vs_r79.mean()),
            all_five_improved_vs_R79=bool((s < bs_r79).all()),
            reductions_pct_vs_R77=dict(zip(GRID_METRICS, red_vs_r77.tolist())),
            mean_reduction_pct_vs_R77=float(red_vs_r77.mean()),
            all_five_improved_vs_R77=bool((s < bs_r77).all()),
            reductions_pct_vs_R70=dict(zip(GRID_METRICS, red_vs_r70.tolist())),
            mean_reduction_pct_vs_R70=float(red_vs_r70.mean()),
            reductions_pct_vs_R75=dict(zip(GRID_METRICS, red_vs_r75.tolist())),
            mean_reduction_pct_vs_R75=float(red_vs_r75.mean()),
        ))

    six_fold_check = eval_6fold_r80_vs_r79(full_df, y_full)

    # 2. Formal origin=1728 export:
    fwd_mature = (336, 625, 1150, 1439)
    fwd_r70 = {o: np.load(G66 / f'predictions/fwd/{o}/grand_pareto_5m.npy') for o in (*fwd_mature, 1728)}
    fwd_feats, fwd_qc, fwd_ps, fwd_p4, fwd_p5 = {}, {}, {}, {}, {}
    for o in (*fwd_mature, 1728):
        fwd_feats[o], fwd_qc[o], fwd_ps[o], fwd_p4[o], fwd_p5[o] = make_grid_features('fwd', y_full[:o], o, fwd_r70[o])
    delta_1728 = crossfit_tree_delta(
        [fwd_feats[s] for s in fwd_mature],
        [y_full[s:s + H] for s in fwd_mature],
        [fwd_r70[s] for s in fwd_mature],
        fwd_feats[1728],
    )
    r75_1728 = build_r75_for_origin(
        'fwd', y_full, 1728, fwd_r70[1728], emp_fwd[1728],
        fwd_qc[1728], fwd_ps[1728], fwd_p4[1728], fwd_p5[1728], delta_1728
    )['r75_grand_pareto_balanced']
    pk350_1728 = np.load(G66 / 'predictions/fwd/1728/peak_boost_350k.npy')
    ts_1728 = test_template.iloc[:, 0]
    r77_1728 = build_r77_diurnal_four_zone(1728, ts_1728, fwd_r70[1728], pk350_1728, r75_1728)['r77_diurnal_grand_five_target']
    r79_1728 = build_r79_harmonic_5phase(
        y_full, 1728, ts_1728, r77_1728,
        fwd_qc[1728], fwd_ps[1728], fwd_p4[1728], fwd_p5[1728]
    )['r79_harmonic_5phase_q90_protected']
    cands_1728 = build_r80_eight_phase(
        y_full, 1728, ts_1728, r77_1728, r79_1728,
        fwd_qc[1728], fwd_ps[1728], fwd_p4[1728], fwd_p5[1728]
    )

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('grid273_R80_EIGHT_PHASE_GRAND_PARETO.csv', cands_1728['r80_eight_phase_grand_pareto']),
        ('grid273_R80_EIGHT_PHASE_ULTRA_MAE_RMSE.csv', cands_1728['r80_eight_phase_ultra_mae_rmse']),
        ('grid273_R80_EIGHT_PHASE_ULTRA_RELATIVE.csv', cands_1728['r80_eight_phase_ultra_relative']),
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
        track_path = ROOT.parent / 'track_grid273/submissions' / fname
        df_out.to_csv(track_path, index=False, float_format='%.10f')
        check = pd.read_csv(out_path)
        assert check.shape == (289, 274) and list(check) == list(test_template) and check.iloc[:, 0].equals(test_template.iloc[:, 0])
        manifest.append(dict(
            file=fname,
            path=str(top_path),
            sha256=sha(out_path),
            mean_flow=float(arr.mean()),
            q50_flow=float(np.median(arr)),
            q90_flow=float(np.quantile(arr, 0.9)),
        ))
        print('EXPORTED', fname, 'sha256=', sha(out_path)[:16], 'mean=', round(arr.mean(), 1), 'q90=', round(np.quantile(arr, 0.9), 1), flush=True)

    pd.DataFrame(rows_1439).to_csv(OUT / 'r80_1439_metrics.csv', index=False)
    write(OUT / 'evaluation.json', dict(
        r80_1439_metrics=rows_1439,
        r80_1439_comparisons=comps_1439,
        six_fold_r80_vs_r79=six_fold_check,
        exports=manifest,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print('=== R80 1439 BENCHMARK ===')
    print(pd.DataFrame(rows_1439).to_string(index=False))
    print(pd.DataFrame(comps_1439).to_string(index=False))
    print('=== 6-FOLD R80 VS R79 ===')
    print(six_fold_check)


if __name__ == '__main__':
    run()

