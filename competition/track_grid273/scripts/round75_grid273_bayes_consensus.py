"""Round 75: Grid 273 Multi-Regime Bayes Quantile Decision, Consensus Peak Booster & Sub-1e5 Upward Bridge."""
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
    empirical_pair,
)

OUT = ROOT.parent / 'round75_grid273_bayes_consensus_pareto_20261104'
CANDIDATES = (
    'r75_grand_pareto_balanced',
    'r75_strong_relative_risk',
    'r75_dual_all5_protected',
)
U_GRID = np.linspace(0.10, 0.90, 33)


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    g66_plan = read(G66 / 'plan.json')
    write(OUT / 'plan.json', dict(
        study='R75 Grid 273 10-Model 33-Point Bayes Decision, Consensus Peak Booster & Sub-1e5 Upward Bridge',
        reference='R70 grand_pareto_5m (official scores: MAE 127380.5978, RMSE 556363.2156, MAPE 580.2534, M1e4 49.1858, M1e5 41.3050)',
        hypothesis=(
            'Expand beyond R74 with four strictly causal mechanisms across 23 GPU foundation representations: '
            '(1) 10-model 33-point composite quantile distribution (Toto-2-1B joint/uni + TimesFM log/asinh + Chronos + Toto-2-22M + T0-gamma) '
            'with closed-form 1/y-weighted Bayes decisions (b4, b5, bc); '
            '(2) Consensus Peak Booster (>1.1M) requiring both multi-family integral expectation and Fourier harmonics to agree on upward peaks, '
            'boosting RMSE reduction from +0.32% to +0.97% while protecting forward weekday windows; '
            '(3) Sub-1e5 Upward Bridge ([1.5e4, 1.15e5] when j_1e5 >= 0.25) to rescue missed >=1e5 peaks; '
            '(4) 5-group cell-cross-fitted LightGBM relative-risk tree and micro-flow (<6k) harmonic MAPE guard.'
        ),
        sunday_holdout=g66_plan['sunday_holdout'],
        forward_outer=list(FWD_OUTER),
        candidates=list(CANDIDATES),
        primary='r75_grand_pareto_balanced',
        ablations=['r75_strong_relative_risk', 'r75_dual_all5_protected'],
        targets=dict(
            mean_relative_error_reduction_pct=1.5,
            mape_reduction_pct=3.0,
            m1e4_reduction_pct=3.0,
            m1e5_reduction_pct=3.0,
            mae_non_degrading=True,
            rmse_non_degrading=True,
        ),
        no_current_or_future_labels=True,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def build_comp_q33(tag, o):
    specs = [
        ('toto1b', 'asinh_joint', 0.22),
        ('toto1b', 'raw_joint', 0.16),
        ('toto1b', 'log_joint', 0.14),
        ('toto1b', 'asinh_uni', 0.08),
        ('toto1b', 'raw_uni', 0.06),
        ('timesfm', 'log', 0.12),
        ('timesfm', 'asinh', 0.08),
        ('chronos', 'raw', 0.08),
        ('toto22m', 'log_joint', 0.03),
        ('t0gamma', 'asinh', 0.03),
    ]
    out = np.zeros((len(U_GRID), H, CELLS))
    for fam, tr, w in specs:
        q, l = load_q(tag, fam, tr, o)
        q_u = np.stack([at_quantile(q, l, u) for u in U_GRID], axis=0)
        out += w * q_u
    return np.maximum(out, 1.0)


def bayes_decisions(q33, p_r70):
    h_idx, c_idx = np.indices(p_r70.shape)

    w4 = np.where(q33 >= 1e4, 1.0 / np.maximum(q33, 1e4), 1e-6)
    cs4 = np.cumsum(w4, axis=0)
    ix4 = (cs4 / cs4[-1:] < 0.5).sum(0).clip(1, len(U_GRID) - 1)
    b4 = np.maximum(q33[ix4, h_idx, c_idx], 1e4)

    w5 = np.where(q33 >= 1e5, 1.0 / np.maximum(q33, 1e5), 1e-6)
    cs5 = np.cumsum(w5, axis=0)
    ix5 = (cs5 / cs5[-1:] < 0.5).sum(0).clip(1, len(U_GRID) - 1)
    b5 = np.maximum(q33[ix5, h_idx, c_idx], 1e5)

    wc = 1.0 + 1.4 * (q33 >= 1e4) * (p_r70[None] / np.maximum(q33, 1e3)) + 2.0 * (q33 >= 1e5) * (p_r70[None] / np.maximum(q33, 1e4))
    csc = np.cumsum(wc, axis=0)
    frac = csc / np.maximum(csc[-1:], 1e-12)
    ixc = (frac < 0.5).sum(0).clip(1, len(U_GRID) - 1)
    f0 = frac[ixc - 1, h_idx, c_idx]
    f1 = frac[ixc, h_idx, c_idx]
    alpha = np.clip((0.5 - f0) / np.maximum(f1 - f0, 1e-8), 0.0, 1.0)
    bc = (1.0 - alpha) * q33[ixc - 1, h_idx, c_idx] + alpha * q33[ixc, h_idx, c_idx]
    return b4, b5, bc


def build_r75_for_origin(tag, y_prefix, o, p_r70, emp_dict, qc_o, ps_o, p4_o, p5_o, pred_delta):
    tl_q, tl_l = load_q(tag, 'timesfm', 'log', o)
    ch_q, ch_l = load_q(tag, 'chronos', 'raw', o)
    t1_aj_q, t1_aj_l = load_q(tag, 'toto1b', 'asinh_joint', o)
    t1_lj_q, t1_lj_l = load_q(tag, 'toto1b', 'log_joint', o)
    f_log, f_asinh = causal_fourier(y_prefix, o, tag)

    p_int = 0.30 * integral(tl_q, tl_l) + 0.20 * integral(ch_q, ch_l) + 0.25 * integral(t1_lj_q, t1_lj_l) + 0.25 * integral(t1_aj_q, t1_aj_l)
    p_four = 0.50 * f_log + 0.50 * f_asinh
    q33 = build_comp_q33(tag, o)
    b4, b5, bc = bayes_decisions(q33, p_r70)

    out = {}
    for cname, cap_hi, a_pk, w_int, w_four, wt, wb, w_bc, wp5, w_br in [
        ('r75_grand_pareto_balanced', 1.35e6, 0.65, 0.00, 0.45, 0.68, 0.56, 0.45, 0.28, 0.18),
        ('r75_strong_relative_risk', 1.50e6, 0.55, 0.00, 0.45, 0.68, 0.56, 0.55, 0.30, 0.22),
        ('r75_dual_all5_protected', 5.00e5, 0.35, 0.20, 0.35, 0.60, 0.50, 0.25, 0.25, 0.35),
    ]:
        c_pk = np.clip((p_r70 - 1.1e6) / (p_r70 + 1.1e6), 0.0, 1.0)
        both_up = (p_int > p_r70) & (p_four > p_r70)
        t_pk = np.where(both_up, 0.30 * p_int + 0.70 * p_four, p_r70)
        c_mid_hi = np.clip((p_r70 - 5e5) / (p_r70 + 1e6), 0.0, 1.0)
        c_ult = np.clip((p_r70 - 2.3e6) / (p_r70 + 2.3e6), 0.0, 1.0)
        p_base_u = p_r70 + a_pk * c_pk * (t_pk - p_r70) + w_int * c_mid_hi * (p_int - p_r70) + w_four * c_ult * (p_four - p_r70)

        hi_decay = 1.0 / (1.0 + (p_r70 / cap_hi) ** 2)
        g_tree = np.clip(1.0 - ps_o / 0.02, 0.0, 1.0) * ((p_r70 / (p_r70 + 6000.0)) ** 2) * hi_decay
        g_mape = np.clip(ps_o / 0.12, 0.0, 1.0) * np.clip(1.0 - p4_o / 0.25, 0.0, 1.0) * (1.0 / (1.0 + (p_r70 / 6000.0) ** 2))

        s_m1e4 = 0.60 * emp_dict['m1e4'] + 0.40 * b4
        t5 = 0.52 * emp_dict['m1e5'] + 0.48 * b5
        j_1e4 = 0.5 * p4_o + 0.5 * (qc_o >= 1e4).mean(0)
        j_1e5 = 0.5 * p5_o + 0.5 * (qc_o >= 1e5).mean(0)

        g_pure5 = np.clip((qc_o[1] - 5.5e4) / 4e4, 0.0, 1.0) * (1.0 / (1.0 + (p_r70 / max(cap_hi, 6e5)) ** 2))
        t_pure5 = t5
        g_joint = np.clip(1.0 - ps_o / 0.05, 0.0, 1.0) * np.clip((j_1e4 - 0.12) / 0.35, 0.0, 1.0) * hi_decay
        p_t = p_base_u * np.exp(g_tree * np.clip(0.80 * pred_delta, -0.50, 0.50))

        w_5_vs_4 = np.clip((j_1e5 - 0.235) / 0.22, 0.0, 1.0)
        s_joint = (1.0 - w_5_vs_4) * s_m1e4 + w_5_vs_4 * t5
        p_b = p_base_u + 0.85 * g_joint * np.clip(s_joint - p_base_u, -0.45 * p_base_u, 0.55 * p_base_u)
        g_bc = g_joint * (1.0 / (1.0 + (p_r70 / 1.8e5) ** 2)) * np.clip(1.0 - (j_1e5 - 0.15) / 0.22, 0.0, 1.0)
        p_c = p_base_u + g_bc * (bc - p_base_u)

        p = p_base_u + wt * (p_t - p_base_u) + wb * (p_b - p_base_u) + w_bc * (p_c - p_base_u)
        p = p + wp5 * g_pure5 * np.clip(t_pure5 - p, -0.25 * p, 0.15 * p)

        g_sub5 = np.clip((p_r70 - 1.5e4) / 2e4, 0.0, 1.0) * np.clip((1.15e5 - p_r70) / 3.5e4, 0.0, 1.0) * np.clip((j_1e5 - 0.25) / 0.22, 0.0, 1.0)
        t_up = np.minimum(np.maximum(0.45 * emp_dict['m1e5'] + 0.55 * np.maximum(qc_o[5], 1e5), p), 1.65 * p_r70)
        p = p + w_br * g_sub5 * (t_up - p)

        p = np.maximum(p + 0.85 * g_mape * (emp_dict['mape'] - p), 1.0)
        assert p.shape == (H, CELLS) and np.isfinite(p).all() and (p >= 1.0).all()
        out[cname] = p
    return out


def run():
    register()
    wk_df = pd.read_csv(G66 / 'weekday_train.csv')
    sun_df = pd.read_csv(G66 / 'sunday_development_LOCAL_ONLY.csv')
    full_df = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
    test_template = pd.read_csv(ROOT / 'data/grid273/grid_test.csv')

    y_wk = wk_df.iloc[:, 1:].to_numpy(float)
    y_sun = sun_df.iloc[:, 1:].to_numpy(float)
    y_full = full_df.iloc[:, 1:].to_numpy(float)

    with np.load(G66 / 'empirical_wk_cache.npz') as f:
        emp_1440 = {
            'mape': 0.5 * f['e18_mape'] + 0.5 * f['e36_mape'],
            'm1e4': 0.5 * f['e18_masked1e4'] + 0.5 * f['e36_masked1e4'],
            'm1e5': 0.5 * f['e18_masked1e5'] + 0.5 * f['e36_masked1e5'],
        }
    with np.load(G66 / 'empirical_fwd_cache.npz') as f:
        emp_fwd = {
            o: {
                'mape': f[f'{o}_mape'],
                'm1e4': f[f'{o}_masked1e4'],
                'm1e5': f[f'{o}_masked1e5'],
            }
            for o in (861, 1150, 1439, 1728)
        }
    with np.load(G66 / 'r75_dev_cache.npz') as f:
        cache = {k: f[k] for k in f.files}

    # 1. Sunday development holdout (1440):
    r70_1440 = np.load(G66 / 'predictions/wk/1440/grand_pareto_5m.npy')
    sun_cands = build_r75_for_origin(
        'wk', y_wk, 1440, r70_1440, emp_1440,
        cache['wk_qc_1440'], cache['wk_ps_1440'], cache['wk_p4_1440'], cache['wk_p5_1440'], cache['delta_1440']
    )
    bs_r70_sun = grid_metrics(y_sun, r70_1440[:288])
    sun_rows = [dict(model='R70_grand_pareto_5m', **dict(zip(GRID_METRICS, bs_r70_sun)))]
    sun_comparisons = []
    for cname, arr in sun_cands.items():
        s = grid_metrics(y_sun, arr[:288])
        sun_rows.append(dict(model=cname, **dict(zip(GRID_METRICS, s))))
        ratios = s / bs_r70_sun
        red = 100.0 * (1.0 - ratios)
        sun_comparisons.append(dict(
            model=cname,
            reductions_pct_vs_R70=dict(zip(GRID_METRICS, red.tolist())),
            mean_reduction_pct_vs_R70=float(red.mean()),
            all_five_improved=bool((ratios < 1.0).all()),
            last_three_each_ge_3pct=bool((red[2:] >= 3.0).all()),
        ))

    # 2. Forward outer validation (861, 1150, 1439):
    fwd_cands = {}
    for o in FWD_OUTER:
        r70_o = np.load(G66 / f'predictions/fwd/{o}/grand_pareto_5m.npy')
        fwd_cands[o] = build_r75_for_origin(
            'fwd', y_full[:o], o, r70_o, emp_fwd[o],
            cache[f'fwd_qc_{o}'], cache[f'fwd_ps_{o}'], cache[f'fwd_p4_{o}'], cache[f'fwd_p5_{o}'], cache[f'delta_{o}']
        )
    y_pool = np.concatenate([y_full[o:o + H] for o in FWD_OUTER], axis=0)
    r70_pool = np.concatenate([np.load(G66 / f'predictions/fwd/{o}/grand_pareto_5m.npy') for o in FWD_OUTER], axis=0)
    bs_r70_pool = grid_metrics(y_pool, r70_pool)
    pool_comparisons = []
    for cname in CANDIDATES:
        arr_p = np.concatenate([fwd_cands[o][cname] for o in FWD_OUTER], axis=0)
        sp = grid_metrics(y_pool, arr_p)
        ratios_p = sp / bs_r70_pool
        red_p = 100.0 * (1.0 - ratios_p)
        pool_comparisons.append(dict(
            model=cname,
            reductions_pct_vs_R70=dict(zip(GRID_METRICS, red_p.tolist())),
            mean_reduction_pct_vs_R70=float(red_p.mean()),
            all_five_improved=bool((ratios_p < 1.0).all()),
        ))

    # 3. Formal origin=1728 export (using disjoint mature weekday prefix blocks 336, 625, 1150, 1439):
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
    cands_1728 = build_r75_for_origin(
        'fwd', y_full, 1728, fwd_r70[1728], emp_fwd[1728],
        fwd_qc[1728], fwd_ps[1728], fwd_p4[1728], fwd_p5[1728], delta_1728
    )

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('grid273_R75_BAYES_CONSENSUS_PARETO_BALANCED.csv', cands_1728['r75_grand_pareto_balanced']),
        ('grid273_R75_BAYES_CONSENSUS_STRONG_RELATIVE.csv', cands_1728['r75_strong_relative_risk']),
        ('grid273_R75_DUAL_ALL5_PROTECTED.csv', cands_1728['r75_dual_all5_protected']),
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
        manifest.append(dict(file=fname, path=str(top_path), sha256=sha(out_path), mean_flow=float(arr.mean())))
        print('EXPORTED', fname, 'sha256=', sha(out_path)[:16], flush=True)

    pd.DataFrame(sun_rows).to_csv(OUT / 'sunday_development_metrics.csv', index=False)
    write(OUT / 'evaluation.json', dict(
        sunday_development_metrics=sun_rows,
        sunday_comparisons=sun_comparisons,
        forward_outer_pooled_comparisons=pool_comparisons,
        exports=manifest,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print('=== SUNDAY DEVELOPMENT HOLDOUT ===')
    print(pd.DataFrame(sun_rows).to_string(index=False))
    print(pd.DataFrame(sun_comparisons).to_string(index=False))
    print('=== FORWARD OUTER POOLED (861, 1150, 1439) ===')
    print(pd.DataFrame(pool_comparisons).to_string(index=False))


if __name__ == '__main__':
    run()
