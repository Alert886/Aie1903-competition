"""Rounds 71–74: Grid 273 Relative-Risk (MAPE / Masked>=1e4 / Masked>=1e5) Optimization & Formal Submission Export."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from round33_protocol import ROOT, read, write, sha
from round41_fit import at_quantile, integral
from round17_specialists import empirical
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

OUT = ROOT.parent / 'round74_grid273_relative_risk_pareto_20261104'
CANDIDATES = ('r74_pareto_balanced', 'r74_pareto_strong_m1e5', 'r74_pareto_strong_m1e4')
TREE_PARAMS = dict(
    objective='regression_l1',
    num_leaves=15,
    max_depth=4,
    learning_rate=0.05,
    min_data_in_leaf=500,
    lambda_l2=10.0,
    verbosity=-1,
    seed=42,
    deterministic=True,
    force_col_wise=True,
)


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    g66_plan = read(G66 / 'plan.json')
    write(OUT / 'plan.json', dict(
        study='R71–R74 Grid 273 relative-risk (MAPE / Masked>=1e4 / Masked>=1e5) optimization with MAE/RMSE protection',
        reference='R70 grand_pareto_5m (official scores: MAE 127380.5978, RMSE 556363.2156, MAPE 580.2534, M1e4 49.1858, M1e5 41.3050)',
        hypothesis=(
            'Combine four strictly causal mechanisms on top of R70 grand_pareto_5m: '
            '(1) Ultra-high peak (>2.5M) log+asinh Fourier anchor to protect and improve MAE & RMSE; '
            '(2) 5-group cell-cross-fitted LightGBM log-ratio residual tree weighted by relative risks on completed past blocks; '
            '(3) Joint empirical + foundation decile probability routing between Masked>=1e4 and Masked>=1e5 harmonic specialists; '
            '(4) Guaranteed >=1e5 quantile gate (q20 >= 60k) and micro-flow (<6k) harmonic MAPE guard. '
            'Target: reduce MAPE, Masked>=1e4, and Masked>=1e5 by >=3% each while keeping MAE and RMSE non-degrading (<0%), '
            'achieving >=1.5% overall mean relative error reduction.'
        ),
        sunday_holdout=g66_plan['sunday_holdout'],
        forward_outer=list(FWD_OUTER),
        candidates=list(CANDIDATES),
        primary='r74_pareto_balanced',
        ablations=['r74_pareto_strong_m1e5', 'r74_pareto_strong_m1e4'],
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


def empirical_pair(y_prefix, cutoff):
    e18 = empirical(y_prefix, cutoff, 18)
    e36 = empirical(y_prefix, cutoff, 36)
    return {
        'mape': 0.5 * e18['mape'] + 0.5 * e36['mape'],
        'm1e4': 0.5 * e18['masked1e4'] + 0.5 * e36['masked1e4'],
        'm1e5': 0.5 * e18['masked1e5'] + 0.5 * e36['masked1e5'],
    }


def make_grid_features(tag, y_prefix, o, p_base):
    cutoff = min(o, len(y_prefix))
    t1_aj, _ = load_q(tag, 'toto1b', 'asinh_joint', o)
    t1_rj, _ = load_q(tag, 'toto1b', 'raw_joint', o)
    t1_lj, _ = load_q(tag, 'toto1b', 'log_joint', o)
    ta, _ = load_q(tag, 'timesfm', 'asinh', o)
    ch, _ = load_q(tag, 'chronos', 'raw', o)
    qc = 0.35 * t1_aj + 0.25 * t1_rj + 0.20 * t1_lj + 0.10 * ta + 0.10 * ch

    clocks = np.arange(cutoff) % 288
    p_s = np.zeros((H, CELLS))
    p_4 = np.zeros((H, CELLS))
    p_5 = np.zeros((H, CELLS))
    p_med = np.zeros((H, CELLS))
    p_hm4 = np.zeros((H, CELLS))
    p_hm5 = np.zeros((H, CELLS))
    for h in range(H):
        c_h = (o + h) % 288
        dist = np.minimum(np.abs(clocks - c_h), 288 - np.abs(clocks - c_h))
        sub = y_prefix[:cutoff][dist <= 6]
        p_s[h] = ((sub > 0) & (sub < 1000)).mean(0)
        p_4[h] = (sub >= 1e4).mean(0)
        p_5[h] = (sub >= 1e5).mean(0)
        p_med[h] = np.median(sub, axis=0)
        m4 = sub >= 1e4
        m5 = sub >= 1e5
        inv4 = np.where(m4, 1.0 / np.maximum(sub, 1.0), 0.0).sum(0) / np.maximum(m4.sum(0), 1)
        inv5 = np.where(m5, 1.0 / np.maximum(sub, 1.0), 0.0).sum(0) / np.maximum(m5.sum(0), 1)
        p_hm4[h] = np.where(m4.any(0), 1.0 / np.maximum(inv4, 1e-12), 1e4)
        p_hm5[h] = np.where(m5.any(0), 1.0 / np.maximum(inv5, 1e-12), 1e5)

    cell_p5 = np.broadcast_to((y_prefix[:cutoff] >= 1e5).mean(0), (H, CELLS))
    cell_p4 = np.broadcast_to((y_prefix[:cutoff] >= 1e4).mean(0), (H, CELLS))
    phase = (o + np.arange(H)) * 2.0 * np.pi / 288.0
    s_ph = np.broadcast_to(np.sin(phase)[:, None], (H, CELLS))
    c_ph = np.broadcast_to(np.cos(phase)[:, None], (H, CELLS))

    feats = np.stack([
        np.log1p(p_base),
        np.log1p(qc[0]), np.log1p(qc[2]), np.log1p(qc[4]), np.log1p(qc[6]), np.log1p(qc[8]),
        np.log1p(t1_aj[3]) - np.log1p(p_base),
        np.log1p(t1_lj[3]) - np.log1p(p_base),
        np.log1p(p_med) - np.log1p(p_base),
        np.log1p(p_hm4) - np.log1p(p_base),
        np.log1p(p_hm5) - np.log1p(p_base),
        p_s, p_4, p_5, cell_p4, cell_p5, s_ph, c_ph,
    ], axis=-1)
    assert np.isfinite(feats).all()
    return feats, qc, p_s, p_4, p_5


def crossfit_tree_delta(train_feats, train_y, train_b, target_feats):
    if not train_feats:
        return np.zeros((H, CELLS))
    x_tr = np.concatenate(train_feats, axis=0)
    y_tr = np.concatenate(train_y, axis=0)
    b_tr = np.concatenate(train_b, axis=0)
    pred_delta = np.zeros((H, CELLS))
    for g in range(5):
        val_c = np.arange(CELLS) % 5 == g
        tr_c = ~val_c
        xg = x_tr[:, tr_c].reshape(-1, x_tr.shape[-1])
        tg = np.clip(np.log(np.maximum(y_tr[:, tr_c], 1.0) / np.maximum(b_tr[:, tr_c], 1.0)), -1.5, 1.5).ravel()
        yr = y_tr[:, tr_c].ravel()
        br = b_tr[:, tr_c].ravel()
        w0g = ((yr > 0) & (yr < 1e4)) * (br / np.maximum(yr, 50.0))
        w0g /= max(float(w0g.mean()), 1e-8)
        w4g = (yr >= 1e4) * (br / np.maximum(yr, 1.0))
        w4g /= max(float(w4g.mean()), 1e-8)
        w5g = (yr >= 1e5) * (br / np.maximum(yr, 1.0))
        w5g /= max(float(w5g.mean()), 1e-8)
        wmg = br / max(float(br.mean()), 1e-8)
        wg = 0.03 * w0g + 0.25 * w4g + 0.64 * w5g + 0.08 * wmg
        bst = lgb.train(TREE_PARAMS, lgb.Dataset(xg, label=tg, weight=wg), num_boost_round=80)
        pred_delta[:, val_c] = bst.predict(target_feats[:, val_c].reshape(-1, target_feats.shape[-1])).reshape(H, val_c.sum())
    return pred_delta


def build_r74_for_origin(tag, y_prefix, o, p_r70, emp_dict, feats_o, qc_o, ps_o, p4_o, p5_o, pred_delta):
    f_log, f_asinh = causal_fourier(y_prefix, o, tag)
    p_ultra = 0.50 * f_log + 0.50 * f_asinh
    c_ultra = np.clip((p_r70 - 2.5e6) / (p_r70 + 2.5e6), 0.0, 1.0)
    p_base_u = p_r70 + 1.0 * c_ultra * (p_ultra - p_r70)

    g_tree = np.clip(1.0 - ps_o / 0.02, 0.0, 1.0) * ((p_r70 / (p_r70 + 6000.0)) ** 2) * (1.0 / (1.0 + (p_r70 / 1.5e6) ** 2))
    g_mape = np.clip(ps_o / 0.12, 0.0, 1.0) * np.clip(1.0 - p4_o / 0.25, 0.0, 1.0) * (1.0 / (1.0 + (p_r70 / 6000.0) ** 2))

    s_m1e4 = 0.65 * emp_dict['m1e4'] + 0.35 * np.maximum(qc_o[2], 1e4)
    t5 = 0.55 * emp_dict['m1e5'] + 0.45 * np.maximum(qc_o[2], 1e5)
    j_1e4 = 0.5 * p4_o + 0.5 * (qc_o >= 1e4).mean(0)
    j_1e5 = 0.5 * p5_o + 0.5 * (qc_o >= 1e5).mean(0)

    g_pure5 = np.clip((qc_o[1] - 6e4) / 4e4, 0.0, 1.0) * (1.0 / (1.0 + (p_r70 / 8e5) ** 2))
    t_pure5 = 0.55 * emp_dict['m1e5'] + 0.45 * qc_o[2]
    g_joint = np.clip(1.0 - ps_o / 0.05, 0.0, 1.0) * np.clip((j_1e4 - 0.12) / 0.35, 0.0, 1.0) * (1.0 / (1.0 + (p_r70 / 1.5e6) ** 2))
    p_t = p_base_u * np.exp(g_tree * np.clip(0.80 * pred_delta, -0.50, 0.50))

    out = {}
    for cname, j5_cut, wt, wb, wp5 in [
        ('r74_pareto_balanced', 0.243, 0.70, 0.56, 0.25),
        ('r74_pareto_strong_m1e5', 0.240, 0.68, 0.55, 0.24),
        ('r74_pareto_strong_m1e4', 0.245, 0.68, 0.55, 0.24),
    ]:
        w_5_vs_4 = np.clip((j_1e5 - j5_cut) / 0.22, 0.0, 1.0)
        s_joint = (1.0 - w_5_vs_4) * s_m1e4 + w_5_vs_4 * t5
        p_b = p_base_u + 0.85 * g_joint * np.clip(s_joint - p_base_u, -0.45 * p_base_u, 0.55 * p_base_u)
        p = p_base_u + wt * (p_t - p_base_u) + wb * (p_b - p_base_u)
        p = p + wp5 * g_pure5 * np.clip(t_pure5 - p, -0.25 * p, 0.15 * p)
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

    # 1. Sunday development holdout (origins 576, 865 -> 1440):
    wk_r70 = {o: np.load(G66 / f'predictions/wk/{o}/grand_pareto_5m.npy') for o in WK_ORIGINS}
    wk_feats = {}
    wk_qc = {}
    wk_ps = {}
    wk_p4 = {}
    wk_p5 = {}
    for o in WK_ORIGINS:
        wk_feats[o], wk_qc[o], wk_ps[o], wk_p4[o], wk_p5[o] = make_grid_features('wk', y_wk, o, wk_r70[o])

    with np.load(G66 / 'empirical_wk_cache.npz') as f:
        emp_1440 = {
            'mape': 0.5 * f['e18_mape'] + 0.5 * f['e36_mape'],
            'm1e4': 0.5 * f['e18_masked1e4'] + 0.5 * f['e36_masked1e4'],
            'm1e5': 0.5 * f['e18_masked1e5'] + 0.5 * f['e36_masked1e5'],
        }
    delta_1440 = crossfit_tree_delta(
        [wk_feats[576], wk_feats[865]],
        [y_wk[576:576 + H], y_wk[865:865 + H]],
        [wk_r70[576], wk_r70[865]],
        wk_feats[1440],
    )
    sun_cands = build_r74_for_origin(
        'wk', y_wk, 1440, wk_r70[1440], emp_1440,
        wk_feats[1440], wk_qc[1440], wk_ps[1440], wk_p4[1440], wk_p5[1440], delta_1440
    )

    bs_r70_sun = grid_metrics(y_sun, wk_r70[1440][:288])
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

    # 2. Formal origin=1728 export (using disjoint mature weekday prefix blocks 336, 625, 1150, 1439):
    fwd_mature = (336, 625, 1150, 1439)
    fwd_r70 = {o: np.load(G66 / f'predictions/fwd/{o}/grand_pareto_5m.npy') for o in (*fwd_mature, 1728)}
    fwd_feats = {}
    fwd_qc = {}
    fwd_ps = {}
    fwd_p4 = {}
    fwd_p5 = {}
    for o in (*fwd_mature, 1728):
        fwd_feats[o], fwd_qc[o], fwd_ps[o], fwd_p4[o], fwd_p5[o] = make_grid_features('fwd', y_full[:o], o, fwd_r70[o])

    delta_1728 = crossfit_tree_delta(
        [fwd_feats[s] for s in fwd_mature],
        [y_full[s:s + H] for s in fwd_mature],
        [fwd_r70[s] for s in fwd_mature],
        fwd_feats[1728],
    )
    emp_1728 = empirical_pair(y_full, 1728)
    cands_1728 = build_r74_for_origin(
        'fwd', y_full, 1728, fwd_r70[1728], emp_1728,
        fwd_feats[1728], fwd_qc[1728], fwd_ps[1728], fwd_p4[1728], fwd_p5[1728], delta_1728
    )

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('grid273_R74_RELATIVE_RISK_PARETO_BALANCED.csv', cands_1728['r74_pareto_balanced']),
        ('grid273_R74_RELATIVE_RISK_STRONG_M1E5.csv', cands_1728['r74_pareto_strong_m1e5']),
        ('grid273_R74_RELATIVE_RISK_STRONG_M1E4.csv', cands_1728['r74_pareto_strong_m1e4']),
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
        exports=manifest,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print(pd.DataFrame(sun_rows).to_string(index=False))
    print(pd.DataFrame(sun_comparisons).to_string(index=False))


if __name__ == '__main__':
    run()
