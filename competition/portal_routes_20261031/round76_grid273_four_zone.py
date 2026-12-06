"""Round 76: Grid 273 Discrepancy Correction, 4-Zone Decoupled Specialist Routing & Five-Target Grand Synthesis."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read, write, sha
from round41_fit import at_quantile, integral
from round66_grid273_evaluate import (
    OUT as G66,
    H,
    CELLS,
    GRID_METRICS,
    WK_ORIGINS,
    FWD_ORIGINS,
    FWD_OUTER,
    grid_metrics,
    load_q,
    causal_fourier,
)
from round74_grid273_relative_risk import (
    make_grid_features,
    crossfit_tree_delta,
)
from round75_grid273_bayes_consensus import build_r75_for_origin

OUT = ROOT.parent / 'round76_grid273_four_zone_synthesis_20261104'
R17 = ROOT.parent / 'round17_specialists_20261103'
R17_ORIGINS = (576, 720, 864, 1008, 1152, 1439)
CANDIDATES = (
    'r76_grand_five_target',
    'r76_ultra_mae_rmse',
    'r76_ultra_relative',
)


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    g66_plan = read(G66 / 'plan.json')
    write(OUT / 'plan.json', dict(
        study='R76 Grid 273 Discrepancy Correction & 4-Zone Decoupled Specialist Synthesis',
        official_discrepancy_diagnosis=dict(
            r70_official=dict(MAE=127380.5978, RMSE=556363.2156, MAPE=580.2534, M1e4=49.1858, M1e5=41.3050),
            r75_official=dict(MAE=130094.4316, RMSE=564964.3570, MAPE=523.9867, M1e4=47.5835, M1e5=40.5929),
            root_causes=[
                '1. Validation domain gap: Sunday holdout (Dec 1) has lower peak variance and no multi-hour high-flow crash anomalies, whereas Friday->Saturday (1439 & 1728) has sharper peaks and sudden mid-flow drops.',
                '2. High-tail compression in R75: setting cap_hi=1.35M caused 1/y relative-risk specialists and trees to pull predictions in [500k, 1.5M] down by -110,021 (-11.4%), compressing q90 from 947,483 (R70) to 831,362 (R75) and degrading official MAE (+2,714) and RMSE (+8,601).',
                '3. Omission of Round 17 loss-aligned neural/convex specialists (s_mape, s_m4, s_m5, ch_mae, ch_rmse) which were trained specifically on log-ratio and tail-moment objectives.',
            ],
        ),
        hypothesis=(
            'Replace overlapping soft adjustments with a 4-Zone Decoupled Specialist Router at 1439 and 1728: '
            '(Zone 1: >500k..800k Peak Isolation) Hard hi_stop=0 above 800k routing purely to the Peak Champion (pk350 + s_mae + ch_mae + ch_rmse), restoring q90 to ~915k..922k; '
            '(Zone 2: >40k Sudden Crash Guard) Gate s_crash_hi triggered when s_mape / b < 0.18, routing to s_mape to eliminate 300+ MAPE points from sudden drops; '
            '(Zone 3: [40k, 600k] M1e5 Specialist Zone) Joint quantile + neural gate g5 routing to s_m5 with a >=0.82*p_peak floor above 250k; '
            '(Zone 4: [1k, 120k] M1e4 & <3.5k Micro MAPE Zone) Disjoint safe_4 and g_micro gates routing to s_m4 and s_mape.'
        ),
        sunday_holdout=g66_plan['sunday_holdout'],
        r17_origins=list(R17_ORIGINS),
        candidates=list(CANDIDATES),
        primary='r76_grand_five_target',
        ablations=['r76_ultra_mae_rmse', 'r76_ultra_relative'],
        targets=dict(
            MAE_lt=125000.0,
            RMSE_lt=550000.0,
            MAPE_around=400.0,
            M1e4_lt=45.0,
            M1e5_lt=39.0,
        ),
        no_current_or_future_labels=True,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def build_r76_four_zone(o, p_r70, pk350, r75_bal):
    with np.load(R17 / f'prepared/{o}.npz') as f:
        b = f['b']
    s_mae = np.load(R17 / f'specialist_gate/mae_regime_neural/prediction_{o}.npy')
    s_mape = np.load(R17 / f'specialist_gate/mape_fixed_neural_scaled/prediction_{o}.npy')
    s_m4 = np.load(R17 / f'specialist_gate/masked1e4_regime_neural/prediction_{o}.npy')
    s_m5 = np.load(R17 / f'specialist_gate/masked1e5_regime_neural/prediction_{o}.npy')
    ch_mae = np.load(R17 / f'champions/mae/prediction_{o}.npy')
    ch_rmse = np.load(R17 / f'champions/rmse/prediction_{o}.npy')

    t1_aj, _ = load_q('fwd', 'toto1b', 'asinh_joint', o)
    t1_rj, _ = load_q('fwd', 'toto1b', 'raw_joint', o)
    t1_lj, _ = load_q('fwd', 'toto1b', 'log_joint', o)
    ta, _ = load_q('fwd', 'timesfm', 'asinh', o)
    ch, _ = load_q('fwd', 'chronos', 'raw', o)
    qc = 0.35 * t1_aj + 0.25 * t1_rj + 0.20 * t1_lj + 0.10 * ta + 0.10 * ch

    hi_stop = np.clip((8.0e5 - p_r70) / (8.0e5 - 5.0e5), 0.0, 1.0)
    s_crash_hi = (
        np.clip((0.18 - s_mape / np.maximum(b, 1.0)) / 0.14, 0.0, 1.0)
        * np.clip((b - 4.0e4) / 4.0e4, 0.0, 1.0)
        * (1.0 / (1.0 + (b / 1.0e6) ** 4))
    )

    safe_4 = np.maximum(
        np.clip((qc[0] - 80.0) / 100.0, 0.0, 1.0) * np.clip((s_mape - 30.0) / 40.0, 0.0, 1.0),
        np.clip((qc[4] - 1200.0) / 1200.0, 0.0, 1.0) * np.clip((s_mape - 45.0) / 45.0, 0.0, 1.0),
    )
    g4 = (1.0 - s_crash_hi) * safe_4 * (1.0 / (1.0 + (b / 1.2e5) ** 2))
    g5 = (1.0 - s_crash_hi) * np.clip((qc[2] - 2.8e4) / 2.8e4, 0.0, 1.0) * np.clip((s_mape - 6e3) / 1.0e4, 0.0, 1.0)
    g_micro = np.clip((3500.0 - qc[4]) / 1800.0, 0.0, 1.0) * np.clip((180.0 - s_mape) / 180.0, 0.0, 1.0)

    out = {}
    for cname, w_pk, w_sm, w_cm, w_cr, w_cr_mp, w4, w5, floor_rat in [
        ('r76_grand_five_target', 0.35, 0.20, 0.20, 0.25, 0.85, 0.94, 0.90, 0.82),
        ('r76_ultra_mae_rmse', 0.35, 0.10, 0.25, 0.30, 0.80, 0.90, 0.86, 0.85),
        ('r76_ultra_relative', 0.35, 0.30, 0.15, 0.20, 0.88, 0.96, 0.92, 0.80),
    ]:
        p_pk_raw = w_pk * pk350 + w_sm * s_mae + w_cm * ch_mae + w_cr * ch_rmse
        p_crash = (1.0 - w_cr_mp) * b + w_cr_mp * s_mape
        p_peak = (1.0 - s_crash_hi) * p_pk_raw + s_crash_hi * p_crash

        p_sub = (1.0 - s_crash_hi) * (0.40 * b + 0.60 * r75_bal) + s_crash_hi * p_crash
        ps = (1.0 - w4 * g4 * (1.0 - g5)) * p_sub + (w4 * g4 * (1.0 - g5)) * s_m4
        ps = (1.0 - w5 * g5) * ps + (w5 * g5) * s_m5
        ps = np.where((p_r70 >= 2.5e5) & (s_crash_hi < 0.1), np.maximum(ps, floor_rat * p_peak), ps)
        ps = (1.0 - 0.90 * g_micro) * ps + (0.90 * g_micro) * s_mape

        p = np.maximum(hi_stop * ps + (1.0 - hi_stop) * p_peak, 1.0)
        assert p.shape == (H, CELLS) and np.isfinite(p).all() and (p >= 1.0).all()
        out[cname] = p
    return out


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

    # 1. Evaluate at origin=1439 (Friday->Saturday holdout matching 1728 day-of-week & having full 23-GPU + R17 suite):
    y_1439 = y_full[1439:1439 + H]
    r16_1439 = np.load(R17 / 'prepared/1439.npz')['b']
    r70_1439 = np.load(G66 / 'predictions/fwd/1439/grand_pareto_5m.npy')
    pk350_1439 = np.load(G66 / 'predictions/fwd/1439/peak_boost_350k.npy')
    r75_1439 = build_r75_for_origin(
        'fwd', y_full[:1439], 1439, r70_1439, emp_fwd[1439],
        cache['fwd_qc_1439'], cache['fwd_ps_1439'], cache['fwd_p4_1439'], cache['fwd_p5_1439'], cache['delta_1439']
    )['r75_grand_pareto_balanced']

    cands_1439 = build_r76_four_zone(1439, r70_1439, pk350_1439, r75_1439)
    bs_r16 = grid_metrics(y_1439, r16_1439)
    bs_r70 = grid_metrics(y_1439, r70_1439)
    bs_r75 = grid_metrics(y_1439, r75_1439)

    rows_1439 = [
        dict(model='R16_official_baseline', **dict(zip(GRID_METRICS, bs_r16)), q90=float(np.quantile(r16_1439, 0.9))),
        dict(model='R70_grand_pareto_5m', **dict(zip(GRID_METRICS, bs_r70)), q90=float(np.quantile(r70_1439, 0.9))),
        dict(model='R75_grand_pareto_balanced', **dict(zip(GRID_METRICS, bs_r75)), q90=float(np.quantile(r75_1439, 0.9))),
    ]
    comps_1439 = []
    for cname, arr in cands_1439.items():
        s = grid_metrics(y_1439, arr)
        rows_1439.append(dict(model=cname, **dict(zip(GRID_METRICS, s)), q90=float(np.quantile(arr, 0.9))))
        red_vs_r70 = 100.0 * (1.0 - s / bs_r70)
        red_vs_r75 = 100.0 * (1.0 - s / bs_r75)
        red_vs_r16 = 100.0 * (1.0 - s / bs_r16)
        comps_1439.append(dict(
            model=cname,
            reductions_pct_vs_R70=dict(zip(GRID_METRICS, red_vs_r70.tolist())),
            mean_reduction_pct_vs_R70=float(red_vs_r70.mean()),
            reductions_pct_vs_R75=dict(zip(GRID_METRICS, red_vs_r75.tolist())),
            mean_reduction_pct_vs_R75=float(red_vs_r75.mean()),
            reductions_pct_vs_R16=dict(zip(GRID_METRICS, red_vs_r16.tolist())),
            mean_reduction_pct_vs_R16=float(red_vs_r16.mean()),
            all_five_improved_vs_R70=bool((s < bs_r70).all()),
        ))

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
    cands_1728 = build_r76_four_zone(1728, fwd_r70[1728], pk350_1728, r75_1728)

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('grid273_R76_FOUR_ZONE_GRAND_SYNTHESIS.csv', cands_1728['r76_grand_five_target']),
        ('grid273_R76_FOUR_ZONE_ULTRA_MAE_RMSE.csv', cands_1728['r76_ultra_mae_rmse']),
        ('grid273_R76_FOUR_ZONE_ULTRA_RELATIVE.csv', cands_1728['r76_ultra_relative']),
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

    pd.DataFrame(rows_1439).to_csv(OUT / 'friday_saturday_1439_metrics.csv', index=False)
    write(OUT / 'evaluation.json', dict(
        friday_saturday_1439_metrics=rows_1439,
        friday_saturday_1439_comparisons=comps_1439,
        exports=manifest,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print('=== FRIDAY->SATURDAY 1439 ALIGNED BENCHMARK ===')
    print(pd.DataFrame(rows_1439).to_string(index=False))
    print(pd.DataFrame(comps_1439).to_string(index=False))


if __name__ == '__main__':
    run()
