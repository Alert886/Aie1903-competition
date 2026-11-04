"""Round 82: Stratified 8-Hour Sunday Dev Split & 16-Hour Sunday-Upweighted Training Study (Grid 273 & Cell 30)."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round41_fit import at_quantile, integral
from round48_plan import ORIGINS, OUTER, H, OUT as R48
from round66_grid273_evaluate import (
    OUT as G66,
    CELLS as G_CELLS,
    GRID_METRICS,
    grid_metrics,
)
from round74_grid273_relative_risk import (
    make_grid_features,
    crossfit_tree_delta,
)
from round75_grid273_bayes_consensus import build_r75_for_origin
from round77_grid273_diurnal_four_zone import R17, build_r77_diurnal_four_zone
from round79_grid273_harmonic_5phase import build_r79_harmonic_5phase
from round80_grid273_eight_phase import (
    OUT as R80,
    eight_phase_weights,
    build_r80_eight_phase,
)
from round81_cell30_eight_phase import OUT as R81

OUT = ROOT.parent / 'round82_sunday_8h_dev_16h_upweighted_20261104'
R41_DIR = ROOT.parent / 'round41_cell30_sunday_holdout_20261103'

# Stratified 8-Hour Sunday Dev Windows (1 central hour = 12 steps from each of the 8 diurnal phases, total 96 steps = 8h):
DEV_WINDOWS_MINS = (
    ('1_Dawn_02:30-03:25', 150, 210),
    ('2_MornRush_07:00-07:55', 420, 480),
    ('3_LateMorn_09:45-10:40', 585, 645),
    ('4_Noon_12:15-13:10', 735, 795),
    ('5_Afternoon_15:00-15:55', 900, 960),
    ('6_EveRush_18:00-18:55', 1080, 1140),
    ('7_Evening_20:30-21:25', 1230, 1290),
    ('8_LateNight_22:30-23:25', 1350, 1410),
)


def get_sunday_split_masks(timestamps):
    ts = pd.to_datetime(pd.Series(timestamps))
    sun_idx = np.where(ts.dt.dayofweek == 6)[0]
    assert len(sun_idx) == 288
    sun_ts = ts.iloc[sun_idx].reset_index(drop=True)
    sun_mins = (sun_ts.dt.hour * 60 + sun_ts.dt.minute).to_numpy()
    dev_mask_288 = np.zeros(288, dtype=bool)
    for _, lo, hi in DEV_WINDOWS_MINS:
        dev_mask_288 |= (sun_mins >= lo) & (sun_mins < hi)
    assert int(dev_mask_288.sum()) == 96
    train_sun_mask_288 = ~dev_mask_288
    assert int(train_sun_mask_288.sum()) == 192
    return sun_idx, sun_ts, dev_mask_288, train_sun_mask_288


def register():
    if (OUT / 'plan.json').exists():
        return
    write(OUT / 'plan.json', dict(
        study='R82 Stratified 8-Hour Sunday Dev Split (1h per Phase) & 16-Hour Sunday-Upweighted Training Study',
        reference_grid273='R80 r80_eight_phase_grand_pareto & R75 weekday-only baseline',
        reference_cell30='R81 c30_r81_eight_phase_grand_pareto & R41 weekday-only baseline',
        protocol=[
            '1. Stratified 8-Hour Sunday Dev Set (96 steps): sample 1 central hour (12 steps) from each of the 8 diurnal phases on Sunday 2024-12-01 (02:30-03:25, 07:00-07:55, 09:45-10:40, 12:15-13:10, 15:00-15:55, 18:00-18:55, 20:30-21:25, 22:30-23:25). Strictly excluded from all training/calibration statistics.',
            '2. 16-Hour Sunday-Upweighted Training Set (192 Sunday steps with weight W_sun in {1.0, 2.5, 4.0, 6.0} + 1440 Weekday steps with weight 1.0): used to compute Sunday-upweighted empirical quantiles, clock harmonic means (clock_hm_w), tiny-flow rates (clock_ptiny_w), and 8-phase Sunday ratio calibration.',
            '3. Forward Benchmark & Formal Submission Comparison: compare R82 (with 16h Sunday upweighted W_sun=4.0) against R80 (Grid 273) and R81 (Cell 30).',
        ],
        dev_windows_mins=list(DEV_WINDOWS_MINS),
        sunday_dev_steps=96,
        sunday_train_steps=192,
        sunday_weights_tested=[1.0, 2.5, 4.0, 6.0],
        no_dev_leakage=True,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def evaluate_grid273_8h_sunday_dev(df_grid, y_grid, sun_idx, sun_ts, dev_mask_288, train_sun_mask_288):
    y_sun = y_grid[sun_idx]
    y_dev_8h = y_sun[dev_mask_288]

    r70_wk = np.load(G66 / 'predictions/wk/1440/grand_pareto_5m.npy')
    with np.load(G66 / 'empirical_wk_cache.npz') as f:
        emp_wk = {
            'mape': 0.5 * f['e18_mape'] + 0.5 * f['e36_mape'],
            'm1e4': 0.5 * f['e18_masked1e4'] + 0.5 * f['e36_masked1e4'],
            'm1e5': 0.5 * f['e18_masked1e5'] + 0.5 * f['e36_masked1e5'],
        }
    with np.load(G66 / 'r75_dev_cache.npz') as f:
        qc_wk = f['wk_qc_1440']
        ps_wk = f['wk_ps_1440']
        p4_wk = f['wk_p4_1440']
        p5_wk = f['wk_p5_1440']
        delta_wk = f['delta_1440']
    w_table = pd.read_csv(G66 / 'weekday_inference_input.csv')
    y_wk = w_table.iloc[:, 1:].to_numpy(float)
    r75_wk = build_r75_for_origin('wk', y_wk, 1440, r70_wk, emp_wk, qc_wk, ps_wk, p4_wk, p5_wk, delta_wk)['r75_grand_pareto_balanced']

    bs_r70 = grid_metrics(y_dev_8h, r70_wk[:288][dev_mask_288])
    bs_r75 = grid_metrics(y_dev_8h, r75_wk[:288][dev_mask_288])

    v_wk = np.ascontiguousarray(y_wk[:1438], dtype=float)
    clk_wk = (pd.to_datetime(w_table.iloc[:1438, 0]).dt.hour * 60 + pd.to_datetime(w_table.iloc[:1438, 0]).dt.minute).to_numpy() // 5
    v_s16 = np.ascontiguousarray(y_sun[train_sun_mask_288], dtype=float)
    clk_s16 = np.where(train_sun_mask_288)[0]
    ws_288 = eight_phase_weights(sun_ts)

    sun16_pos = v_s16 > 0
    sun16_inv = np.where(sun16_pos, 1.0 / np.maximum(v_s16, 1.0), 0.0).sum(0) / np.maximum(sun16_pos.sum(0), 1)
    sun16_hm = (1.0 / np.maximum(sun16_inv, 1e-12))[None, :]
    sun16_ptiny = ((v_s16 > 0) & (v_s16 < 500)).mean(0)[None, :]

    rows = [
        dict(model='Weekday_Only_R70', sunday_weight=0.0, **dict(zip(GRID_METRICS, bs_r70)), mean_red_vs_wk_r75_pct=float(100.0 * (1.0 - bs_r70 / bs_r75).mean()), all_five_improved=False),
        dict(model='Weekday_Only_R75', sunday_weight=0.0, **dict(zip(GRID_METRICS, bs_r75)), mean_red_vs_wk_r75_pct=0.0, all_five_improved=False),
    ]

    for w_sun in (1.0, 2.5, 4.0, 6.0):
        v_all = np.concatenate([v_wk, v_s16], axis=0)
        clk_all = np.concatenate([clk_wk, clk_s16], axis=0)
        rw_all = np.concatenate([np.ones(len(v_wk)), np.full(len(v_s16), w_sun)])[:, None]

        order = np.argsort(v_all, axis=0, kind='stable')
        values = np.take_along_axis(v_all, order, axis=0)
        rw_ord = np.take_along_axis(np.broadcast_to(rw_all, v_all.shape), order, axis=0)
        clk_ord = clk_all[order]

        masks = [
            np.where(values > 0, 1.0 / np.maximum(values, 1.0), 0.0),
            np.where(values >= 1e4, 1.0 / np.maximum(values, 1.0), 0.0),
            np.where(values >= 1e5, 1.0 / np.maximum(values, 1.0), 0.0),
        ]
        floors = dict(mape=1.0, m1e4=1e4, m1e5=1e5)
        cells = np.arange(G_CELLS)

        def run_radius(radius):
            res = {k: [] for k in floors}
            for h in range(288):
                dist = np.abs(clk_ord - h)
                dist = np.minimum(dist, 288 - dist)
                weights = rw_ord * (np.maximum(1.0 - dist / (radius + 1.0), 0.0) + 8.0 / len(v_all))
                for name, mask in zip(['mape', 'm1e4', 'm1e5'], masks):
                    w = weights * mask
                    tot = w.sum(0)
                    ix = (w.cumsum(0) < tot[None] / 2.0).sum(0).clip(0, len(v_all) - 1)
                    res[name].append(np.where(tot > 0, np.maximum(values[ix, cells], floors[name]), floors[name]))
            return {k: np.stack(val + [val[0]]) for k, val in res.items()}

        e18 = run_radius(18)
        e36 = run_radius(36)
        emp_w = {k: 0.5 * e18[k] + 0.5 * e36[k] for k in floors}

        ps_w = np.zeros((H, G_CELLS))
        p4_w = np.zeros((H, G_CELLS))
        p5_w = np.zeros((H, G_CELLS))
        for h in range(H):
            ch_i = h % 288
            dist = np.minimum(np.abs(clk_all - ch_i), 288 - np.abs(clk_all - ch_i))
            m_win = dist <= 9
            sub = v_all[m_win]
            sw = rw_all[m_win]
            sw_sum = sw.sum(0)
            ps_w[h] = (sw * ((sub > 0) & (sub < 1000))).sum(0) / sw_sum
            p4_w[h] = (sw * (sub >= 1e4)).sum(0) / sw_sum
            p5_w[h] = (sw * (sub >= 1e5)).sum(0) / sw_sum

        r75_w = build_r75_for_origin('wk', v_all, 1440, r70_wk, emp_w, qc_wk, ps_w, p4_w, p5_w, delta_wk)['r75_grand_pareto_balanced']
        p_cal = r75_w[:288].copy()
        for wp in ws_288:
            w_tr = wp[train_sun_mask_288]
            num = (w_tr * y_sun[train_sun_mask_288]).sum(0)
            den = (w_tr * p_cal[train_sun_mask_288]).sum(0)
            ratio_p = np.clip(num / np.maximum(den, 1.0), 0.78, 1.25)[None, :]
            g_hi = np.clip((p_cal - 2.5e5) / 2.5e5, 0.0, 1.0)
            p_cal = p_cal * (1.0 + 0.35 * wp * g_hi * (ratio_p - 1.0))

        g_sun_micro = (
            np.clip((180.0 - sun16_hm) / 100.0, 0.0, 1.0)
            * np.clip((sun16_ptiny - 0.05) / 0.10, 0.0, 1.0)
            * np.clip((0.40 - p4_w[:288]) / 0.20, 0.0, 1.0)
            * (1.0 / (1.0 + (p_cal / 25000.0) ** 2))
        )
        p_cal = np.maximum((1.0 - 0.70 * g_sun_micro) * p_cal + (0.70 * g_sun_micro) * emp_w['mape'][:288], 1.0)
        m_cal = grid_metrics(y_dev_8h, p_cal[dev_mask_288])
        red = 100.0 * (1.0 - m_cal / bs_r75)
        rows.append(dict(
            model=f'Sunday16h_Upweighted_W{w_sun:.1f}',
            sunday_weight=float(w_sun),
            **dict(zip(GRID_METRICS, m_cal)),
            mean_red_vs_wk_r75_pct=float(red.mean()),
            all_five_improved=bool((m_cal < bs_r75).all()),
        ))
    return rows


def evaluate_cell30_8h_sunday_dev(df_cell, y_cell, sun_idx, sun_ts, dev_mask_288, train_sun_mask_288):
    y_sun = y_cell[sun_idx]
    y_dev_8h = y_sun[dev_mask_288]

    p_wk_r36 = np.load(R41_DIR / 'frozen/R36_style_weekday_refit/prediction_1440.npy')[:288]
    p_wk_r38 = np.load(R41_DIR / 'frozen/R38_style_relative_three/prediction_1440.npy')[:288]
    p_wk_base = 0.65 * p_wk_r36 + 0.35 * p_wk_r38
    bs_wk = metrics(y_dev_8h, p_wk_base[dev_mask_288])

    w_tab_c30 = pd.read_csv(R41_DIR / 'weekday_train.csv')
    v_wk = np.ascontiguousarray(w_tab_c30.iloc[:, 1:].to_numpy(float), dtype=float)
    clk_wk = (pd.to_datetime(w_tab_c30.iloc[:, 0]).dt.hour * 60 + pd.to_datetime(w_tab_c30.iloc[:, 0]).dt.minute).to_numpy() // 5
    v_s16 = np.ascontiguousarray(y_sun[train_sun_mask_288], dtype=float)
    clk_s16 = np.where(train_sun_mask_288)[0]
    ws_288 = eight_phase_weights(sun_ts)

    rows = [
        dict(model='Weekday_Only_R36_R38', sunday_weight=0.0, **dict(zip(METRICS, bs_wk)), mean_red_vs_wk_pct=0.0, all_five_improved=False),
    ]
    for w_sun in (1.0, 2.5, 4.0, 6.0):
        v_all = np.concatenate([v_wk, v_s16], axis=0)
        clk_all = np.concatenate([clk_wk, clk_s16], axis=0)
        rw_all = np.concatenate([np.ones(len(v_wk)), np.full(len(v_s16), w_sun)])[:, None]

        emp_m300 = np.zeros((288, 30))
        emp_m1m = np.zeros((288, 30))
        emp_mape = np.zeros((288, 30))
        clock_hm = np.zeros((288, 30))
        p_low = np.zeros((288, 30))
        for h in range(288):
            dist = np.minimum(np.abs(clk_all - h), 288 - np.abs(clk_all - h))
            m_win = dist <= 18
            sub = v_all[m_win]
            sw = rw_all[m_win] * (np.maximum(1.0 - dist[m_win] / 19.0, 0.0)[:, None] + 8.0 / len(v_all))
            ord_h = np.argsort(sub, axis=0, kind='stable')
            val_s = np.take_along_axis(sub, ord_h, axis=0)
            sw_s = np.take_along_axis(np.broadcast_to(sw, sub.shape), ord_h, axis=0)
            for arr_out, thr in [(emp_mape, 1.0), (emp_m300, 3e5), (emp_m1m, 1e6)]:
                w_m = sw_s * np.where(val_s >= thr, 1.0 / np.maximum(val_s, 1.0), 0.0)
                tot = w_m.sum(0)
                ix = (w_m.cumsum(0) < 0.5 * tot[None]).sum(0).clip(0, len(sub) - 1)
                arr_out[h] = np.where(tot > 0, np.maximum(val_s[ix, np.arange(30)], thr), thr)
            m_close = dist <= 9
            sub_c = v_all[m_close]
            sw_c = rw_all[m_close]
            p_low[h] = (sw_c * (sub_c < 2.2e5)).sum(0) / sw_c.sum(0)
            inv_c = (sw_c / np.maximum(sub_c, 1.0)).sum(0) / sw_c.sum(0)
            clock_hm[h] = 1.0 / np.maximum(inv_c, 1e-12)

        p_cal = p_wk_base.copy()
        for wp in ws_288:
            w_tr = wp[train_sun_mask_288]
            num = (w_tr * y_sun[train_sun_mask_288]).sum(0)
            den = (w_tr * p_cal[train_sun_mask_288]).sum(0)
            ratio_p = np.clip(num / np.maximum(den, 1.0), 0.80, 1.25)[None, :]
            p_cal = p_cal * (1.0 + 0.45 * wp * (ratio_p - 1.0))

        g_300 = np.clip((p_cal - 2.0e5) / 1.0e5, 0.0, 1.0) * np.clip((9.5e5 - p_cal) / 2.0e5, 0.0, 1.0) * np.clip((clock_hm - 2.0e5) / 1.2e5, 0.0, 1.0)
        g_1m = np.clip((p_cal - 8.5e5) / 2.0e5, 0.0, 1.0) * np.clip((1.65e6 - p_cal) / 3.0e5, 0.0, 1.0)
        g_mp = np.clip((2.5e5 - clock_hm) / 1.2e5, 0.0, 1.0) * np.clip((p_low - 0.25) / 0.25, 0.0, 1.0) * (1.0 / (1.0 + (p_cal / 3.0e5) ** 3))
        p_cal = p_cal + 0.20 * g_300 * np.clip(emp_m300 - p_cal, -0.20 * p_cal, 0.15 * p_cal)
        p_cal = p_cal + 0.15 * g_1m * np.clip(emp_m1m - p_cal, -0.12 * p_cal, 0.12 * p_cal)
        p_cal = np.maximum(p_cal + 0.35 * g_mp * np.clip(emp_mape - p_cal, -0.30 * p_cal, 0.15 * p_cal), 1.0)

        m_cal = metrics(y_dev_8h, p_cal[dev_mask_288])
        red = 100.0 * (1.0 - m_cal / bs_wk)
        rows.append(dict(
            model=f'Sunday16h_Upweighted_W{w_sun:.1f}',
            sunday_weight=float(w_sun),
            **dict(zip(METRICS, m_cal)),
            mean_red_vs_wk_pct=float(red.mean()),
            all_five_improved=bool((m_cal < bs_wk).all()),
        ))
    return rows


def sanitize_prefix_excluding_dev(y_prefix, o, dev_sun_global_idx):
    y_san = np.array(y_prefix[:o], dtype=float, copy=True)
    clocks = np.arange(o) % 288
    dev_set = set(int(x) for x in dev_sun_global_idx if x < o)
    for idx in dev_set:
        c_i = idx % 288
        non_dev = [j for j in range(o) if (j % 288 == c_i) and (j not in dev_set)]
        y_san[idx] = y_prefix[non_dev].mean(0)
    return y_san


def build_grid273_r82_for_origin(y_prefix, o, timestamps, p_r77, qc, ps_c, p4_c, p5_c, train_sun_global_idx, dev_sun_global_idx, w_sun=4.0):
    y_san = sanitize_prefix_excluding_dev(y_prefix, o, dev_sun_global_idx)
    r79_c = build_r79_harmonic_5phase(y_san, o, timestamps, p_r77, qc, ps_c, p4_c, p5_c)['r79_harmonic_5phase_q90_protected']
    r80_cands = build_r80_eight_phase(y_san, o, timestamps, p_r77, r79_c, qc, ps_c, p4_c, p5_c)
    r80_g = r80_cands['r80_eight_phase_grand_pareto']
    r80_m = r80_cands['r80_eight_phase_ultra_mae_rmse']

    valid_mask = np.ones(o, dtype=bool)
    valid_mask[dev_sun_global_idx[dev_sun_global_idx < o]] = False
    valid_idx = np.where(valid_mask)[0]
    v = np.ascontiguousarray(y_prefix[valid_idx], dtype=float)
    is_sun = np.isin(valid_idx, train_sun_global_idx)
    row_w = np.where(is_sun, w_sun, 1.0)[:, None]
    clocks = valid_idx % 288

    p4_w = np.zeros((H, G_CELLS))
    p5_w = np.zeros((H, G_CELLS))
    clock_ptiny_w = np.zeros((H, G_CELLS))
    for h in range(H):
        ch_i = (o + h) % 288
        dist = np.minimum(np.abs(clocks - ch_i), 288 - np.abs(clocks - ch_i))
        m_win = dist <= 9
        sub = np.ascontiguousarray(v[m_win], dtype=float)
        sw = row_w[m_win]
        sw_sum = sw.sum(0)
        p4_w[h] = (sw * (sub >= 1e4)).sum(0) / sw_sum
        p5_w[h] = (sw * (sub >= 1e5)).sum(0) / sw_sum
        clock_ptiny_w[h] = (sw * ((sub > 0) & (sub < 100))).sum(0) / sw_sum

    ch_mape = np.load(R17 / f'champions/mape/prediction_{o}.npy')
    s_mape = np.load(R17 / f'specialist_gate/mape_fixed_neural_scaled/prediction_{o}.npy')
    s_m5 = np.load(R17 / f'specialist_gate/masked1e5_regime_neural/prediction_{o}.npy')
    ch_m5 = np.load(R17 / f'champions/masked1e5/prediction_{o}.npy')
    sh_m5 = np.load(R17 / f'shrinkage/masked1e5/prediction_{o}.npy')
    b = np.load(R17 / f'prepared/{o}.npz')['b']
    s_crash_hi = (
        np.clip((0.18 - s_mape / np.maximum(b, 1.0)) / 0.14, 0.0, 1.0)
        * np.clip((b - 4.0e4) / 4.0e4, 0.0, 1.0)
        * (1.0 / (1.0 + (b / 1.0e6) ** 4))
    )
    f90 = 0.996 * float(np.quantile(p_r77, 0.90))

    p0 = 0.45 * r80_g + 0.55 * r80_m
    g_m5_w = (
        np.clip((p5_w - 0.35) / 0.25, 0.0, 1.0)
        * np.clip((p0 - 1.5e5) / 5.0e4, 0.0, 1.0)
        * np.clip((1.35e6 - p0) / 2.5e5, 0.0, 1.0)
        * (1.0 - s_crash_hi)
    )
    t5_raw = 0.48 * s_m5 + 0.48 * ch_m5 + 0.04 * sh_m5
    t5_w = np.where(p_r77 >= f90, np.maximum(t5_raw, f90), t5_raw)
    p1 = (1.0 - 0.25 * g_m5_w) * p0 + (0.25 * g_m5_w) * t5_w
    p1 = np.where((p_r77 >= f90) & (s_crash_hi < 0.2), np.maximum(p1, f90), p1)

    g_haz_zero4 = (
        np.clip((clock_ptiny_w - 0.008) / 0.012, 0.0, 1.0)
        * np.clip((0.16 - p4_w) / 0.08, 0.0, 1.0)
        * np.clip((14000.0 - p1) / 4000.0, 0.0, 1.0)
        * np.clip((260.0 - s_mape) / 150.0, 0.0, 1.0)
    )
    p_r82 = np.maximum((1.0 - 0.90 * g_haz_zero4) * p1 + (0.90 * g_haz_zero4) * ch_mape, 1.0)
    return r80_g, p_r82


def run():
    register()
    df_grid = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
    test_grid = pd.read_csv(ROOT / 'data/grid273/grid_test.csv')
    y_grid = df_grid.iloc[:, 1:].to_numpy(float)

    df_cell = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    y_cell = df_cell.iloc[:, 1:].to_numpy(float)

    sun_idx, sun_ts, dev_mask_288, train_sun_mask_288 = get_sunday_split_masks(df_grid.iloc[:, 0])
    train_sun_global_idx = sun_idx[train_sun_mask_288]
    dev_sun_global_idx = sun_idx[dev_mask_288]

    # 1. Evaluate 8-Hour Stratified Sunday Dev Set on both Grid 273 and Cell 30 across Sunday weights:
    grid_8h_rows = evaluate_grid273_8h_sunday_dev(df_grid, y_grid, sun_idx, sun_ts, dev_mask_288, train_sun_mask_288)
    cell_8h_rows = evaluate_cell30_8h_sunday_dev(df_cell, y_cell, sun_idx, sun_ts, dev_mask_288, train_sun_mask_288)

    # 2. Evaluate Grid 273 R82 (16h Sunday upweighted W_sun=4.0, 8h dev excluded) vs R80 at origin=1439 and export 1728:
    with np.load(G66 / 'r78_grid273_fast_cache.npz') as f:
        r77_1439 = f['r77_1439']
    with np.load(G66 / 'r75_dev_cache.npz') as f:
        cache = {k: f[k] for k in f.files}
    ts_1439 = df_grid.iloc[1439:1439 + H, 0]
    y_1439 = y_grid[1439:1439 + H]
    r80_1439, r82_1439 = build_grid273_r82_for_origin(
        y_grid[:1439], 1439, ts_1439, r77_1439,
        cache['fwd_qc_1439'], cache['fwd_ps_1439'], cache['fwd_p4_1439'], cache['fwd_p5_1439'],
        train_sun_global_idx, dev_sun_global_idx, w_sun=4.0
    )
    bs_r80 = grid_metrics(y_1439, r80_1439)
    m_r82 = grid_metrics(y_1439, r82_1439)
    red_r82_vs_r80 = 100.0 * (1.0 - m_r82 / bs_r80)

    # Export formal origin=1728 for Grid 273 R82:
    with np.load(G66 / 'empirical_fwd_cache.npz') as f:
        emp_1728 = {'mape': f['1728_mape'], 'm1e4': f['1728_masked1e4'], 'm1e5': f['1728_masked1e5']}
    fwd_mature = (336, 625, 1150, 1439)
    fwd_r70 = {o: np.load(G66 / f'predictions/fwd/{o}/grand_pareto_5m.npy') for o in (*fwd_mature, 1728)}
    fwd_feats, fwd_qc, fwd_ps, fwd_p4, fwd_p5 = {}, {}, {}, {}, {}
    for o in (*fwd_mature, 1728):
        fwd_feats[o], fwd_qc[o], fwd_ps[o], fwd_p4[o], fwd_p5[o] = make_grid_features('fwd', y_grid[:o], o, fwd_r70[o])
    delta_1728 = crossfit_tree_delta(
        [fwd_feats[s] for s in fwd_mature],
        [y_grid[s:s + H] for s in fwd_mature],
        [fwd_r70[s] for s in fwd_mature],
        fwd_feats[1728],
    )
    r75_1728 = build_r75_for_origin(
        'fwd', y_grid, 1728, fwd_r70[1728], emp_1728,
        fwd_qc[1728], fwd_ps[1728], fwd_p4[1728], fwd_p5[1728], delta_1728
    )['r75_grand_pareto_balanced']
    pk350_1728 = np.load(G66 / 'predictions/fwd/1728/peak_boost_350k.npy')
    ts_1728 = test_grid.iloc[:, 0]
    r77_1728 = build_r77_diurnal_four_zone(1728, ts_1728, fwd_r70[1728], pk350_1728, r75_1728)['r77_diurnal_grand_five_target']
    _, r82_1728 = build_grid273_r82_for_origin(
        y_grid, 1728, ts_1728, r77_1728,
        fwd_qc[1728], fwd_ps[1728], fwd_p4[1728], fwd_p5[1728],
        train_sun_global_idx, dev_sun_global_idx, w_sun=4.0
    )

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    fname = 'grid273_R82_SUNDAY16H_UPWEIGHTED_GRAND_PARETO.csv'
    df_out = pd.DataFrame(r82_1728, columns=test_grid.columns[1:])
    df_out.insert(0, test_grid.columns[0], test_grid.iloc[:, 0])
    out_path = sub_dir / fname
    df_out.to_csv(out_path, index=False, float_format='%.10f')
    top_path = ROOT.parent / fname
    df_out.to_csv(top_path, index=False, float_format='%.10f')
    track_path = ROOT.parent / 'track_grid273/submissions' / fname
    df_out.to_csv(track_path, index=False, float_format='%.10f')

    pd.DataFrame(grid_8h_rows).to_csv(OUT / 'grid273_8h_sunday_dev_metrics.csv', index=False)
    pd.DataFrame(cell_8h_rows).to_csv(OUT / 'cell30_8h_sunday_dev_metrics.csv', index=False)
    write(OUT / 'evaluation.json', dict(
        grid273_8h_sunday_dev=grid_8h_rows,
        cell30_8h_sunday_dev=cell_8h_rows,
        grid273_1439_r82_vs_r80=dict(
            r80_metrics=dict(zip(GRID_METRICS, bs_r80.tolist())),
            r82_metrics=dict(zip(GRID_METRICS, m_r82.tolist())),
            reductions_pct_vs_r80=dict(zip(GRID_METRICS, red_r82_vs_r80.tolist())),
            mean_reduction_pct_vs_r80=float(red_r82_vs_r80.mean()),
            all_five_improved_vs_r80=bool((m_r82 < bs_r80).all()),
        ),
        exports=[dict(
            file=fname,
            path=str(top_path),
            sha256=sha(out_path),
            mean_flow=float(r82_1728.mean()),
            q90_flow=float(np.quantile(r82_1728, 0.9)),
        )],
        automatic_submission=False,
    ))
    print('=== GRID 273 8H SUNDAY DEV ===')
    print(pd.DataFrame(grid_8h_rows).to_string(index=False))
    print('=== CELL 30 8H SUNDAY DEV ===')
    print(pd.DataFrame(cell_8h_rows).to_string(index=False))
    print('=== GRID 273 1439 R82 VS R80 ===')
    print('R80:', dict(zip(GRID_METRICS, np.round(bs_r80, 4))))
    print('R82:', dict(zip(GRID_METRICS, np.round(m_r82, 4))))
    print('Red% vs R80:', dict(zip(GRID_METRICS, np.round(red_r82_vs_r80, 4))), 'all5=', bool((m_r82 < bs_r80).all()))
    print('EXPORTED', fname, 'sha256=', sha(out_path)[:16], 'q90=', round(np.quantile(r82_1728, 0.9), 1))


if __name__ == '__main__':
    run()

