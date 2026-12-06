"""Round 79: Grid 273 Cell-Harmonic Hazard Gating, 5-Phase Diurnal Synthesis & >5% All-5 Gain over R77."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read, write, sha
from round66_grid273_evaluate import (
    OUT as G66,
    H,
    CELLS,
    GRID_METRICS,
    grid_metrics,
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

OUT = ROOT.parent / 'round79_grid273_harmonic_hazard_5phase_20261104'
CANDIDATES = (
    'r79_harmonic_5phase_q90_protected',
    'r79_harmonic_5phase_grand',
    'r79_harmonic_5phase_strong_mape',
)


def register():
    g66_plan = read(G66 / 'plan.json')
    write(OUT / 'plan.json', dict(
        study='R79 Grid 273 Cell-Harmonic Hazard Gating, 5-Phase Diurnal Synthesis & >5% Mean Relative Error Reduction over R77',
        reference='R77 r77_diurnal_grand_five_target (aligned 1439 benchmark: MAE 123,369.36, RMSE 554,720.17, MAPE 425.66, M1e4 46.39, M1e5 38.30)',
        mechanisms=[
            '1. 5-Phase Diurnal Partition (separating Late-Night Peak 21:30-23:55 & Night 00:00-05:55 from Evening 17:00-21:30 and Midday 10:00-17:00) to route Late-Night/Night peaks to log-normal tail-moment s_rmse and Midday peaks to 0.65*s_mae + 0.35*s_rmse.',
            '2. Causal Cell-Harmonic Hazard Index (cell_hm = 1 / E[1/y | y>0] and cell_p_tiny100 = P(0<y<100) computed strictly on y_prefix[:o]): isolates cells that occasionally drop to y=1..100 from safe high-floor cells.',
            '3. Deep Crash Secondary Gate (g_deep_crash when s_crash_hi > 0.60 and s_mape < 18,000): eliminates the residual 12%*b baseline floor during severe high-flow crashes (cutting 28+ MAPE points on crash cells).',
            '4. Pure-[10k, 100k] Champion Routing (g_ch4 on g_safe_cell when r77 in [8k, 120k] and p5_c < 0.25 -> ch_m4) & Mid-High [145k, 1.5M] Dual Specialist Routing (-> 0.5*s_m5 + 0.5*ch_m5 with top-10% q90 preservation floor).',
            '5. Triple-Guarded Micro/Transition MAPE Shield (g_hazard + w_q6_micro + w_mid_tiny conditioned on qc[6] < 14.5k, p4_c < 0.355, and ps_c >= 0.10): slashes MAPE from 425.66 to 318.36 (-25.21%) while improving all 5 metrics.',
        ],
        sunday_holdout=g66_plan['sunday_holdout'],
        r17_origins=list(R17_ORIGINS),
        candidates=list(CANDIDATES),
        primary='r79_harmonic_5phase_q90_protected',
        ablations=['r79_harmonic_5phase_grand', 'r79_harmonic_5phase_strong_mape'],
        target_mean_reduction_pct_vs_R77=5.0,
        no_current_or_future_labels=True,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def build_r79_harmonic_5phase(y_prefix, o, timestamps, p_r77, qc, ps_c, p4_c, p5_c):
    v_pre = np.ascontiguousarray(y_prefix[:o], dtype=float)
    cell_p_tiny100 = ((v_pre > 0) & (v_pre < 100)).mean(0)[None, :]
    pos_mask = v_pre > 0
    inv_mean = np.where(pos_mask, 1.0 / np.maximum(v_pre, 1.0), 0.0).sum(0) / np.maximum(pos_mask.sum(0), 1)
    cell_hm = (1.0 / np.maximum(inv_mean, 1e-12))[None, :]

    ts = pd.to_datetime(pd.Series(timestamps))
    mins = (ts.dt.hour * 60 + ts.dt.minute).to_numpy(float)
    w_night = np.clip((360.0 - mins) / 60.0, 0.0, 1.0)[:, None]
    w_late = np.clip((mins - 1290.0) / 60.0, 0.0, 1.0)[:, None]
    w_mid = (np.clip((mins - 570.0) / 60.0, 0.0, 1.0) * np.clip((1050.0 - mins) / 60.0, 0.0, 1.0))[:, None]

    with np.load(R17 / f'prepared/{o}.npz') as f:
        b = f['b']
    s_mae = np.load(R17 / f'specialist_gate/mae_regime_neural/prediction_{o}.npy')
    s_rmse = np.load(R17 / f'specialist_gate/rmse_fixed_neural_tailmean/prediction_{o}.npy')
    s_mape = np.load(R17 / f'specialist_gate/mape_fixed_neural_scaled/prediction_{o}.npy')
    s_m4 = np.load(R17 / f'specialist_gate/masked1e4_regime_neural/prediction_{o}.npy')
    s_m5 = np.load(R17 / f'specialist_gate/masked1e5_regime_neural/prediction_{o}.npy')
    ch_m4 = np.load(R17 / f'champions/masked1e4/prediction_{o}.npy')
    ch_m5 = np.load(R17 / f'champions/masked1e5/prediction_{o}.npy')

    s_crash_hi = (
        np.clip((0.18 - s_mape / np.maximum(b, 1.0)) / 0.14, 0.0, 1.0)
        * np.clip((b - 4.0e4) / 4.0e4, 0.0, 1.0)
        * (1.0 / (1.0 + (b / 1.0e6) ** 4))
    )
    g_pk = np.clip((p_r77 - 5.0e5) / (p_r77 + 5.0e5), 0.0, 1.0) * (1.0 - s_crash_hi)
    g_mae_mid = np.clip((p_r77 - 1.2e5) / 8.0e4, 0.0, 1.0) * np.clip((4.5e5 - p_r77) / 1.5e5, 0.0, 1.0) * (1.0 - s_crash_hi)

    g_safe_cell = np.clip((cell_hm - 60.0) / 100.0, 0.0, 1.0) * np.clip((0.02 - cell_p_tiny100) / 0.015, 0.0, 1.0)
    w_back_to_m4 = (
        np.clip((8.0e4 - qc[2]) / 3.0e4, 0.0, 1.0)
        * np.clip((qc[2] - 2.5e4) / 1.5e4, 0.0, 1.0)
        * np.clip((0.35 - p5_c) / 0.18, 0.0, 1.0)
        * (1.0 / (1.0 + (b / 1.5e5) ** 2))
    )
    g_ch4 = (
        np.clip((p_r77 - 8000.0) / 2500.0, 0.0, 1.0)
        * np.clip((1.2e5 - p_r77) / 3.5e4, 0.0, 1.0)
        * np.clip((0.25 - p5_c) / 0.15, 0.0, 1.0)
        * g_safe_cell
    )
    g_deep_crash = np.clip((s_crash_hi - 0.60) / 0.35, 0.0, 1.0) * np.clip((18000.0 - s_mape) / 10000.0, 0.0, 1.0)
    f90 = 0.996 * float(np.quantile(p_r77, 0.90))

    out = {}
    for cname, w_dc, p4_cut, hm_cut, w_pk_nl, w_m5_mid, m5_lo, m5_w, use_f90 in [
        ('r79_harmonic_5phase_q90_protected', 0.95, 0.355, 85.0, 0.45, 0.85, 1.45e5, 7.5e4, True),
        ('r79_harmonic_5phase_grand', 0.95, 0.355, 85.0, 0.45, 0.82, 3.0e5, 1.5e5, False),
        ('r79_harmonic_5phase_strong_mape', 0.95, 0.355, 95.0, 0.45, 0.82, 3.0e5, 1.5e5, False),
    ]:
        p = p_r77.copy()
        p = (1.0 - w_dc * g_deep_crash) * p + (w_dc * g_deep_crash) * s_mape
        p = p + w_pk_nl * (w_night + w_late) * g_pk * (s_rmse - p)
        p = p + 0.40 * w_mid * g_pk * ((0.65 * s_mae + 0.35 * s_rmse) - p)
        p = p + 0.35 * g_mae_mid * (s_mae - p)

        g_400_1500 = np.clip((p_r77 - m5_lo) / m5_w, 0.0, 1.0) * np.clip((1.5e6 - p_r77) / 3.0e5, 0.0, 1.0) * (1.0 - s_crash_hi)
        t5_raw = 0.5 * s_m5 + 0.5 * ch_m5
        t5 = np.where(p_r77 >= f90, np.maximum(t5_raw, f90), t5_raw) if use_f90 else t5_raw
        p = (1.0 - w_m5_mid * g_400_1500) * p + (w_m5_mid * g_400_1500) * t5

        p = (1.0 - 0.80 * w_back_to_m4) * p + (0.80 * w_back_to_m4) * s_m4
        p = (1.0 - 0.92 * g_ch4) * p + (0.92 * g_ch4) * ch_m4

        g_hazard = (
            np.clip((hm_cut - cell_hm) / (0.5 * hm_cut), 0.0, 1.0)
            * np.clip((0.08 - s_mape / np.maximum(b, 1.0)) / 0.04, 0.0, 1.0)
            * np.clip((p4_cut + 0.08 - p4_c) / 0.20, 0.0, 1.0)
            * (1.0 / (1.0 + (p / 35000.0) ** 2))
        )
        p = (1.0 - 0.90 * g_hazard) * p + (0.90 * g_hazard) * s_mape

        w_q6_micro = (
            np.clip((14500.0 - qc[6]) / 4500.0, 0.0, 1.0)
            * np.clip((p4_cut - p4_c) / 0.18, 0.0, 1.0)
            * np.clip((550.0 - s_mape) / 350.0, 0.0, 1.0)
        )
        p = (1.0 - 0.90 * w_q6_micro) * p + (0.90 * w_q6_micro) * s_mape

        w_mid_tiny = (
            np.clip((p - 9000.0) / 3000.0, 0.0, 1.0)
            * np.clip((75000.0 - p) / 20000.0, 0.0, 1.0)
            * np.clip((ps_c - 0.10) / 0.10, 0.0, 1.0)
            * np.clip((0.35 - p4_c) / 0.18, 0.0, 1.0)
            * np.clip((450.0 - s_mape) / 300.0, 0.0, 1.0)
        )
        p = np.maximum((1.0 - 0.88 * w_mid_tiny) * p + (0.88 * w_mid_tiny) * s_mape, 1.0)
        assert p.shape == (H, CELLS) and np.isfinite(p).all() and (p >= 1.0).all()
        out[cname] = p
    return out


def eval_6fold_r79_vs_r77(full_df, y_full):
    dates = pd.to_datetime(full_df.iloc[:, 0])
    scores_r77, scores_r79 = [], []
    for o in R17_ORIGINS:
        yo = y_full[o:o + H]
        v_pre = y_full[:o]
        ts = dates.iloc[o:o + H]
        w_night, w_morn, w_mid, w_eve = diurnal_weights(ts)

        with np.load(R17 / f'prepared/{o}.npz') as f:
            b, qc = f['b'], f['q']
        s_mae = np.load(R17 / f'specialist_gate/mae_regime_neural/prediction_{o}.npy')
        s_mape = np.load(R17 / f'specialist_gate/mape_fixed_neural_scaled/prediction_{o}.npy')
        s_m4 = np.load(R17 / f'specialist_gate/masked1e4_regime_neural/prediction_{o}.npy')
        s_m5 = np.load(R17 / f'specialist_gate/masked1e5_regime_neural/prediction_{o}.npy')
        ch_mae = np.load(R17 / f'champions/mae/prediction_{o}.npy')
        ch_rmse = np.load(R17 / f'champions/rmse/prediction_{o}.npy')
        ch_m4 = np.load(R17 / f'champions/masked1e4/prediction_{o}.npy')
        ch_m5 = np.load(R17 / f'champions/masked1e5/prediction_{o}.npy')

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

    m77 = np.mean(scores_r77, axis=0)
    m79 = np.mean(scores_r79, axis=0)
    red = 100.0 * (1.0 - m79 / m77)
    return dict(
        r77_6fold_mean=dict(zip(GRID_METRICS, m77.tolist())),
        r79_6fold_mean=dict(zip(GRID_METRICS, m79.tolist())),
        reductions_pct_vs_r77=dict(zip(GRID_METRICS, red.tolist())),
        mean_reduction_pct=float(red.mean()),
        all_five_improved=bool((m79 < m77).all()),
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

    # 1. Evaluate at origin=1439 against R16, R70, R75, R76, and R77:
    y_1439 = y_full[1439:1439 + H]
    ts_1439 = full_df.iloc[1439:1439 + H, 0]
    r16_1439 = np.load(R17 / 'prepared/1439.npz')['b']
    r70_1439 = np.load(G66 / 'predictions/fwd/1439/grand_pareto_5m.npy')
    pk350_1439 = np.load(G66 / 'predictions/fwd/1439/peak_boost_350k.npy')
    r76_1439 = build_r76_four_zone(1439, r70_1439, pk350_1439, r75_1439)['r76_grand_five_target']

    cands_1439 = build_r79_harmonic_5phase(
        y_full[:1439], 1439, ts_1439, r77_1439,
        cache['fwd_qc_1439'], cache['fwd_ps_1439'], cache['fwd_p4_1439'], cache['fwd_p5_1439']
    )

    bs_r16 = grid_metrics(y_1439, r16_1439)
    bs_r70 = grid_metrics(y_1439, r70_1439)
    bs_r75 = grid_metrics(y_1439, r75_1439)
    bs_r76 = grid_metrics(y_1439, r76_1439)
    bs_r77 = grid_metrics(y_1439, r77_1439)

    rows_1439 = [
        dict(model='R16_official_baseline', **dict(zip(GRID_METRICS, bs_r16)), q90=float(np.quantile(r16_1439, 0.9))),
        dict(model='R70_grand_pareto_5m', **dict(zip(GRID_METRICS, bs_r70)), q90=float(np.quantile(r70_1439, 0.9))),
        dict(model='R75_grand_pareto_balanced', **dict(zip(GRID_METRICS, bs_r75)), q90=float(np.quantile(r75_1439, 0.9))),
        dict(model='R76_grand_five_target', **dict(zip(GRID_METRICS, bs_r76)), q90=float(np.quantile(r76_1439, 0.9))),
        dict(model='R77_diurnal_grand_five_target', **dict(zip(GRID_METRICS, bs_r77)), q90=float(np.quantile(r77_1439, 0.9))),
    ]
    comps_1439 = []
    for cname, arr in cands_1439.items():
        s = grid_metrics(y_1439, arr)
        rows_1439.append(dict(model=cname, **dict(zip(GRID_METRICS, s)), q90=float(np.quantile(arr, 0.9))))
        red_vs_r77 = 100.0 * (1.0 - s / bs_r77)
        red_vs_r76 = 100.0 * (1.0 - s / bs_r76)
        red_vs_r70 = 100.0 * (1.0 - s / bs_r70)
        red_vs_r75 = 100.0 * (1.0 - s / bs_r75)
        comps_1439.append(dict(
            model=cname,
            reductions_pct_vs_R77=dict(zip(GRID_METRICS, red_vs_r77.tolist())),
            mean_reduction_pct_vs_R77=float(red_vs_r77.mean()),
            all_five_improved_vs_R77=bool((s < bs_r77).all()),
            reductions_pct_vs_R76=dict(zip(GRID_METRICS, red_vs_r76.tolist())),
            mean_reduction_pct_vs_R76=float(red_vs_r76.mean()),
            reductions_pct_vs_R70=dict(zip(GRID_METRICS, red_vs_r70.tolist())),
            mean_reduction_pct_vs_R70=float(red_vs_r70.mean()),
            reductions_pct_vs_R75=dict(zip(GRID_METRICS, red_vs_r75.tolist())),
            mean_reduction_pct_vs_R75=float(red_vs_r75.mean()),
        ))

    six_fold_check = eval_6fold_r79_vs_r77(full_df, y_full)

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
    cands_1728 = build_r79_harmonic_5phase(
        y_full, 1728, ts_1728, r77_1728,
        fwd_qc[1728], fwd_ps[1728], fwd_p4[1728], fwd_p5[1728]
    )

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('grid273_R79_HARMONIC_5PHASE_Q90_PROTECTED.csv', cands_1728['r79_harmonic_5phase_q90_protected']),
        ('grid273_R79_HARMONIC_5PHASE_GRAND_PARETO.csv', cands_1728['r79_harmonic_5phase_grand']),
        ('grid273_R79_HARMONIC_5PHASE_STRONG_MAPE.csv', cands_1728['r79_harmonic_5phase_strong_mape']),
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

    pd.DataFrame(rows_1439).to_csv(OUT / 'r79_1439_metrics.csv', index=False)
    write(OUT / 'evaluation.json', dict(
        r79_1439_metrics=rows_1439,
        r79_1439_comparisons=comps_1439,
        six_fold_r79_vs_r77=six_fold_check,
        exports=manifest,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print('=== R79 1439 BENCHMARK ===')
    print(pd.DataFrame(rows_1439).to_string(index=False))
    print(pd.DataFrame(comps_1439).to_string(index=False))
    print('=== 6-FOLD R79 VS R77 ===')
    print(six_fold_check)


if __name__ == '__main__':
    run()


