"""Round 77: Grid 273 Diurnal-Phase Conditioned 4-Zone Synthesis (Night Trough, Morning Rush, Midday & Evening Peak)."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read, write, sha
from round41_fit import integral
from round66_grid273_evaluate import (
    OUT as G66,
    H,
    CELLS,
    GRID_METRICS,
    FWD_OUTER,
    grid_metrics,
    load_q,
)
from round74_grid273_relative_risk import (
    make_grid_features,
    crossfit_tree_delta,
)
from round75_grid273_bayes_consensus import build_r75_for_origin
from round76_grid273_four_zone import build_r76_four_zone

OUT = ROOT.parent / 'round77_grid273_diurnal_four_zone_20261104'
R17 = ROOT.parent / 'round17_specialists_20261103'
R17_ORIGINS = (576, 720, 864, 1008, 1152, 1439)
CANDIDATES = (
    'r77_diurnal_grand_five_target',
    'r77_diurnal_ultra_mae_rmse',
    'r77_diurnal_ultra_relative',
)


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    g66_plan = read(G66 / 'plan.json')
    write(OUT / 'plan.json', dict(
        study='R77 Grid 273 Diurnal-Phase Conditioned 4-Zone Specialist Synthesis',
        reference='R76 four-zone decoupled synthesis & R70/R75 official anchors',
        diurnal_findings=[
            '1. Night Trough (00:00-05:55): median flow drops to 1,406 (16x lower than Evening Peak 22,808), while tiny-flow rate (0<y<1000) jumps to 26.7% (3.9x higher than Evening 6.9%). Multi-family integral expectation p_int achieves lowest peak MAE (805k) and RMSE (1,337k) at night.',
            '2. Morning Rush (06:00-09:55): log-normal tail-moment ch_rmse over-predicts morning peaks by +118,869 (MAE 585k vs pk350 523.6k); removing ch_rmse during Morning Rush and routing to 0.45*pk350 + 0.35*b + 0.20*s_mae eliminates morning overshoot.',
            '3. Midday (10:00-16:55) & Evening/Late-Night Peak (17:00-23:55): evening peak flow reaches mean 772k-841k with strong negative bias (-406k to -752k); routing to tail-moment ch_rmse + ch_mae + p_int + s_mae cuts both MAE and RMSE.',
        ],
        hypothesis=(
            'Condition the 4-Zone Decoupled Specialist Router on smooth diurnal phase weights (w_night, w_morn, w_mid, w_eve) '
            'computed strictly from known target timestamps: '
            '(1) Diurnal Peak Expert: Night (p_int+pk350+b+ch_mae+ch_rmse), Morning Rush (pk350+b+s_mae with zero ch_rmse overshoot), '
            'Midday (pk350+s_mae+ch_mae+ch_rmse), and Evening Peak (p_int+s_mae+ch_mae+ch_rmse); '
            '(2) Diurnal Sub-500k Backbone: higher R75 Bayes relative weight at Night (0.70) and safe neural MAE weight (s_mae above 120k) during Daytime/Evening; '
            '(3) Night-amplified micro-flow MAPE guard (w_micro_diu = 0.90 + 0.04 * w_night).'
        ),
        sunday_holdout=g66_plan['sunday_holdout'],
        r17_origins=list(R17_ORIGINS),
        candidates=list(CANDIDATES),
        primary='r77_diurnal_grand_five_target',
        ablations=['r77_diurnal_ultra_mae_rmse', 'r77_diurnal_ultra_relative'],
        no_current_or_future_labels=True,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def diurnal_weights(timestamps):
    ts = pd.to_datetime(pd.Series(timestamps))
    mins = (ts.dt.hour * 60 + ts.dt.minute).to_numpy(float)
    w_night = np.clip((360.0 - mins) / 60.0, 0.0, 1.0)[:, None]
    w_morn = (np.clip((mins - 330.0) / 60.0, 0.0, 1.0) * np.clip((630.0 - mins) / 60.0, 0.0, 1.0))[:, None]
    w_eve = np.clip((mins - 990.0) / 60.0, 0.0, 1.0)[:, None]
    w_mid = np.maximum(1.0 - w_night - w_morn - w_eve, 0.0)
    w_sum = w_night + w_morn + w_mid + w_eve
    return w_night / w_sum, w_morn / w_sum, w_mid / w_sum, w_eve / w_sum


def build_r77_diurnal_four_zone(o, timestamps, p_r70, pk350, r75_bal):
    with np.load(R17 / f'prepared/{o}.npz') as f:
        b = f['b']
    s_mae = np.load(R17 / f'specialist_gate/mae_regime_neural/prediction_{o}.npy')
    s_mape = np.load(R17 / f'specialist_gate/mape_fixed_neural_scaled/prediction_{o}.npy')
    s_m4 = np.load(R17 / f'specialist_gate/masked1e4_regime_neural/prediction_{o}.npy')
    s_m5 = np.load(R17 / f'specialist_gate/masked1e5_regime_neural/prediction_{o}.npy')
    ch_mae = np.load(R17 / f'champions/mae/prediction_{o}.npy')
    ch_rmse = np.load(R17 / f'champions/rmse/prediction_{o}.npy')

    tl_q, tl_l = load_q('fwd', 'timesfm', 'log', o)
    ch_q, ch_l = load_q('fwd', 'chronos', 'raw', o)
    t1_aj_q, t1_aj_l = load_q('fwd', 'toto1b', 'asinh_joint', o)
    t1_lj_q, t1_lj_l = load_q('fwd', 'toto1b', 'log_joint', o)
    ta_q, _ = load_q('fwd', 'timesfm', 'asinh', o)
    t1_rj_q, _ = load_q('fwd', 'toto1b', 'raw_joint', o)

    p_int = 0.30 * integral(tl_q, tl_l) + 0.20 * integral(ch_q, ch_l) + 0.25 * integral(t1_lj_q, t1_lj_l) + 0.25 * integral(t1_aj_q, t1_aj_l)
    qc = 0.35 * t1_aj_q + 0.25 * t1_rj_q + 0.20 * t1_lj_q + 0.10 * ta_q + 0.10 * ch_q

    w_night, w_morn, w_mid, w_eve = diurnal_weights(timestamps)

    hi_stop = np.clip((8.0e5 - p_r70) / (8.0e5 - 5.0e5), 0.0, 1.0)
    s_crash_hi = (
        np.clip((0.18 - s_mape / np.maximum(b, 1.0)) / 0.14, 0.0, 1.0)
        * np.clip((b - 4.0e4) / 4.0e4, 0.0, 1.0)
        * (1.0 / (1.0 + (b / 1.0e6) ** 4))
    )

    g_120k = np.clip((b - 2.5e4) / 2.5e4, 0.0, 1.0) * np.clip((b - 1.2e5) / 8.0e4, 0.0, 1.0)
    s_mae_safe = (1.0 - g_120k) * b + g_120k * s_mae
    p_sub_diurnal_raw = (
        w_night * (0.30 * b + 0.70 * r75_bal)
        + w_morn * (0.40 * b + 0.60 * r75_bal)
        + (w_mid + w_eve) * (0.25 * b + 0.15 * s_mae_safe + 0.60 * r75_bal)
    )

    safe_4 = np.maximum(
        np.clip((qc[0] - 80.0) / 100.0, 0.0, 1.0) * np.clip((s_mape - 30.0) / 40.0, 0.0, 1.0),
        np.clip((qc[4] - 1150.0) / 1150.0, 0.0, 1.0) * np.clip((s_mape - 42.0) / 42.0, 0.0, 1.0),
    )
    g4 = (1.0 - s_crash_hi) * safe_4 * (1.0 / (1.0 + (b / 1.2e5) ** 2))
    g5 = (1.0 - s_crash_hi) * np.clip((qc[2] - 2.8e4) / 2.8e4, 0.0, 1.0) * np.clip((s_mape - 6.0e3) / 1.0e4, 0.0, 1.0)
    g_micro = np.clip((3500.0 - qc[4]) / 1800.0, 0.0, 1.0) * np.clip((180.0 - s_mape) / 180.0, 0.0, 1.0)
    w_micro_diu = 0.90 + 0.04 * w_night

    out = {}
    for cname, wn_int, we_cr, w_cr_mp, w4, w5, fl_rat in [
        ('r77_diurnal_grand_five_target', 0.35, 0.35, 0.88, 0.95, 0.91, 0.78),
        ('r77_diurnal_ultra_mae_rmse', 0.40, 0.38, 0.85, 0.93, 0.89, 0.82),
        ('r77_diurnal_ultra_relative', 0.30, 0.30, 0.90, 0.96, 0.92, 0.76),
    ]:
        p_pk_night = wn_int * p_int + 0.25 * pk350 + (0.40 - wn_int) * b + 0.15 * ch_mae + 0.20 * ch_rmse
        p_pk_morn = 0.45 * pk350 + 0.35 * b + 0.20 * s_mae
        p_pk_mid = 0.30 * pk350 + 0.30 * s_mae + 0.20 * ch_mae + 0.20 * ch_rmse
        p_pk_eve = 0.20 * p_int + (0.55 - we_cr) * s_mae + 0.25 * ch_mae + we_cr * ch_rmse
        p_pk_diurnal = w_night * p_pk_night + w_morn * p_pk_morn + w_mid * p_pk_mid + w_eve * p_pk_eve

        p_crash = (1.0 - w_cr_mp) * b + w_cr_mp * s_mape
        p_peak = (1.0 - s_crash_hi) * p_pk_diurnal + s_crash_hi * p_crash
        p_sub = (1.0 - s_crash_hi) * p_sub_diurnal_raw + s_crash_hi * p_crash

        ps = (1.0 - w4 * g4 * (1.0 - g5)) * p_sub + (w4 * g4 * (1.0 - g5)) * s_m4
        ps = (1.0 - w5 * g5) * ps + (w5 * g5) * s_m5
        ps = np.where((p_r70 >= 2.5e5) & (s_crash_hi < 0.1), np.maximum(ps, fl_rat * p_peak), ps)
        ps = (1.0 - w_micro_diu * g_micro) * ps + (w_micro_diu * g_micro) * s_mape

        p = np.maximum(hi_stop * ps + (1.0 - hi_stop) * p_peak, 1.0)
        assert p.shape == (H, CELLS) and np.isfinite(p).all() and (p >= 1.0).all()
        out[cname] = p
    return out


def eval_6fold_diurnal_vs_static(full_df, y_full):
    dates = pd.to_datetime(full_df.iloc[:, 0])
    scores_stat, scores_diu = [], []
    for o in R17_ORIGINS:
        yo = y_full[o:o + H]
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

        for use_diurnal, bag in [(False, scores_stat), (True, scores_diu)]:
            if use_diurnal:
                p_pk_raw = (
                    w_night * (0.40 * b + 0.30 * ch_mae + 0.30 * ch_rmse)
                    + w_morn * (0.50 * b + 0.50 * s_mae)
                    + w_mid * (0.30 * b + 0.30 * s_mae + 0.20 * ch_mae + 0.20 * ch_rmse)
                    + w_eve * (0.20 * b + 0.20 * s_mae + 0.25 * ch_mae + 0.35 * ch_rmse)
                )
            else:
                p_pk_raw = 0.35 * b + 0.20 * s_mae + 0.20 * ch_mae + 0.25 * ch_rmse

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
            w_m = (0.85 + 0.05 * w_night) if use_diurnal else 0.85
            ps = (1.0 - w_m * g_micro) * ps + (w_m * g_micro) * s_mape
            p = np.maximum(hi_stop * ps + (1.0 - hi_stop) * p_peak, 1.0)
            bag.append(grid_metrics(yo, p))
    m_stat = np.mean(scores_stat, axis=0)
    m_diu = np.mean(scores_diu, axis=0)
    return dict(
        static_6fold_mean=dict(zip(GRID_METRICS, m_stat.tolist())),
        diurnal_6fold_mean=dict(zip(GRID_METRICS, m_diu.tolist())),
        all_five_improved_by_diurnal=bool((m_diu < m_stat).all()),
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

    # 1. Evaluate at origin=1439 against R16, R70, R75, and R76:
    y_1439 = y_full[1439:1439 + H]
    ts_1439 = full_df.iloc[1439:1439 + H, 0]
    r16_1439 = np.load(R17 / 'prepared/1439.npz')['b']
    r70_1439 = np.load(G66 / 'predictions/fwd/1439/grand_pareto_5m.npy')
    pk350_1439 = np.load(G66 / 'predictions/fwd/1439/peak_boost_350k.npy')
    r75_1439 = build_r75_for_origin(
        'fwd', y_full[:1439], 1439, r70_1439, emp_fwd[1439],
        cache['fwd_qc_1439'], cache['fwd_ps_1439'], cache['fwd_p4_1439'], cache['fwd_p5_1439'], cache['delta_1439']
    )['r75_grand_pareto_balanced']
    r76_1439 = build_r76_four_zone(1439, r70_1439, pk350_1439, r75_1439)['r76_grand_five_target']
    cands_1439 = build_r77_diurnal_four_zone(1439, ts_1439, r70_1439, pk350_1439, r75_1439)

    bs_r16 = grid_metrics(y_1439, r16_1439)
    bs_r70 = grid_metrics(y_1439, r70_1439)
    bs_r75 = grid_metrics(y_1439, r75_1439)
    bs_r76 = grid_metrics(y_1439, r76_1439)

    rows_1439 = [
        dict(model='R16_official_baseline', **dict(zip(GRID_METRICS, bs_r16)), q90=float(np.quantile(r16_1439, 0.9))),
        dict(model='R70_grand_pareto_5m', **dict(zip(GRID_METRICS, bs_r70)), q90=float(np.quantile(r70_1439, 0.9))),
        dict(model='R75_grand_pareto_balanced', **dict(zip(GRID_METRICS, bs_r75)), q90=float(np.quantile(r75_1439, 0.9))),
        dict(model='R76_grand_five_target', **dict(zip(GRID_METRICS, bs_r76)), q90=float(np.quantile(r76_1439, 0.9))),
    ]
    comps_1439 = []
    for cname, arr in cands_1439.items():
        s = grid_metrics(y_1439, arr)
        rows_1439.append(dict(model=cname, **dict(zip(GRID_METRICS, s)), q90=float(np.quantile(arr, 0.9))))
        red_vs_r76 = 100.0 * (1.0 - s / bs_r76)
        red_vs_r70 = 100.0 * (1.0 - s / bs_r70)
        red_vs_r75 = 100.0 * (1.0 - s / bs_r75)
        comps_1439.append(dict(
            model=cname,
            reductions_pct_vs_R76=dict(zip(GRID_METRICS, red_vs_r76.tolist())),
            mean_reduction_pct_vs_R76=float(red_vs_r76.mean()),
            all_five_improved_vs_R76=bool((s < bs_r76).all()),
            reductions_pct_vs_R70=dict(zip(GRID_METRICS, red_vs_r70.tolist())),
            mean_reduction_pct_vs_R70=float(red_vs_r70.mean()),
            reductions_pct_vs_R75=dict(zip(GRID_METRICS, red_vs_r75.tolist())),
            mean_reduction_pct_vs_R75=float(red_vs_r75.mean()),
        ))

    six_fold_check = eval_6fold_diurnal_vs_static(full_df, y_full)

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
    cands_1728 = build_r77_diurnal_four_zone(1728, ts_1728, fwd_r70[1728], pk350_1728, r75_1728)

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('grid273_R77_DIURNAL_FOUR_ZONE_GRAND.csv', cands_1728['r77_diurnal_grand_five_target']),
        ('grid273_R77_DIURNAL_ULTRA_MAE_RMSE.csv', cands_1728['r77_diurnal_ultra_mae_rmse']),
        ('grid273_R77_DIURNAL_ULTRA_RELATIVE.csv', cands_1728['r77_diurnal_ultra_relative']),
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

    pd.DataFrame(rows_1439).to_csv(OUT / 'diurnal_1439_metrics.csv', index=False)
    write(OUT / 'evaluation.json', dict(
        diurnal_1439_metrics=rows_1439,
        diurnal_1439_comparisons=comps_1439,
        six_fold_diurnal_vs_static=six_fold_check,
        exports=manifest,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print('=== DIURNAL 1439 BENCHMARK ===')
    print(pd.DataFrame(rows_1439).to_string(index=False))
    print(pd.DataFrame(comps_1439).to_string(index=False))
    print('=== 6-FOLD DIURNAL VS STATIC ===')
    print(six_fold_check)


if __name__ == '__main__':
    run()
