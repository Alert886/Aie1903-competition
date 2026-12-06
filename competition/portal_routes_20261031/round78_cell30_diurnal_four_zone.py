"""Round 78: Cell 30 Diurnal-Phase Conditioned 4-Zone Synthesis & Formal Submission Export."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round41_fit import at_quantile, integral
from round30_decisions import decision
from round36_robust import basis as gate_basis, fit as gate_fit
from round48_plan import ORIGINS, OUTER, H, OUT as R48
from round48_fit import load_quantiles
from round50_state_trees import OUT as R50, make_features, train_model
from round52_five_metric_bayes import prefix_scales, load_composite_deciles, five_metric_bayes_decision
from round54_ultra_high_gate_bayes import OUT as R54
from round55_mae_rmse_regime_quantile import build_candidates_for_origin as build_r55
from round56_fourier_regime_hybrid import OUT as R56, build_candidates_for_origin as build_r56
from round57_dual_regime_fourier_integral import build_candidates_for_origin as build_r57
from round58_consensus_tail_booster import build_candidates_for_origin as build_r58
from round59_pareto_bridge_and_bound import build_candidates_for_origin as build_r59
from round60_gpu_representations import G60, load_gpu_variant, build_candidates_for_origin as build_r60
from round61_cell_scale_calibrated_gpu_pareto import build_candidates_for_origin as build_r61
from round64_toto2_t0beta_families import OUT as R64, G64, load_toto_variant, build_candidates_for_origin as build_r64
from round65_seven_family_grand_pareto import OUT as R65, load_t0beta, build_candidates_for_origin as build_r65

OUT = ROOT.parent / 'round78_cell30_diurnal_four_zone_20261104'
R45_DIR = ROOT.parent / 'round45_cell30_consensus_fusion_20261104'
R36_DIR = ROOT.parent / 'round36_cell30_robust_20261103'
CELLS = 30
CANDIDATES = (
    'c30_diurnal_grand_pareto',
    'c30_diurnal_strong_relative',
    'c30_diurnal_peak_mae_rmse',
)
TREE_PARAMS = dict(
    objective='regression_l1',
    num_leaves=15,
    max_depth=4,
    learning_rate=0.05,
    min_data_in_leaf=200,
    lambda_l2=15.0,
    verbosity=-1,
    seed=42,
    deterministic=True,
    force_col_wise=True,
)


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    write(OUT / 'plan.json', dict(
        study='R78 Cell 30 Diurnal-Phase Conditioned 4-Zone Synthesis & Multi-Family Relative-Risk Tree',
        reference='R48 R45_style_causal_rebuild (frozen) & R64/R65 7-family Pareto baselines',
        diurnal_findings=[
            '1. Night Trough (00:00-05:55): median flow drops to 395,767 (4.4x lower than Evening Peak 1,730,514), while sub-300k fraction jumps to 41.7% (vs 0.0% in Evening Peak).',
            '2. Morning Rush (06:00-09:55): scale-calibrated r64_g61 overshoots morning ramp-up; routing Morning Rush to 0.65*r64_br + 0.35*r65_br eliminates morning overshoot.',
            '3. Midday (10:00-16:55) & Evening/Late-Night Peak (17:00-23:55): 99.9%-100.0% of flows are >=300k and 83.2%-87.2% are >=1M; routing above 1.25M to 0.60*r64_g61 + 0.40*r65_tb cuts peak RMSE and MAE.',
        ],
        hypothesis=(
            'Transfer the Diurnal-Phase 4-Zone Decoupled Architecture from Grid 273 (R76/R77) to Cell 30: '
            '(1) Diurnal Backbone conditioned on smooth partition of unity (w_night, w_morn, w_mid, w_eve) with hard high-peak isolation above 1.65M; '
            '(2) 5-group cell-cross-fitted LightGBM relative-risk log-ratio residual tree trained strictly on completed past weekday blocks; '
            '(3) Disjoint Zone M300k ([150k, 900k] when j_300 >= 0.28 and q20 < 650k) and Zone M1M ([800k, 1.65M] when q20 >= 600k and j_1m >= 0.35) routing to hybrid empirical + 8-model quantile specialists; '
            '(4) Night/Morning low-flow (<260k) MAPE guard.'
        ),
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        candidates=list(CANDIDATES),
        primary='c30_diurnal_grand_pareto',
        ablations=['c30_diurnal_strong_relative', 'c30_diurnal_peak_mae_rmse'],
        no_current_or_future_labels=True,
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


def empirical_cell30_pair(v_prefix, o):
    v = v_prefix[:o]
    order = np.argsort(v, axis=0, kind='stable')
    values = np.take_along_axis(v, order, axis=0)
    masks = [
        np.ones_like(values),
        np.where(values > 0, 1.0 / np.maximum(values, 1.0), 0.0),
        np.where(values >= 3e5, 1.0 / np.maximum(values, 1.0), 0.0),
        np.where(values >= 1e6, 1.0 / np.maximum(values, 1.0), 0.0),
    ]
    floors = dict(mae=0.0, rmse=0.0, mape=1.0, m300k=3e5, m1m=1e6)
    cells = np.arange(v.shape[1])

    def run_radius(radius):
        res = {k: [] for k in floors}
        for h in range(288):
            dist = np.abs(order % 288 - (o + h) % 288)
            dist = np.minimum(dist, 288 - dist)
            weights = np.maximum(1.0 - dist / (radius + 1.0), 0.0) + 8.0 / o
            res['rmse'].append((weights * values).sum(0) / weights.sum(0))
            for name, mask in zip(['mae', 'mape', 'm300k', 'm1m'], masks):
                w = weights * mask
                tot = w.sum(0)
                ix = (w.cumsum(0) < tot[None] / 2.0).sum(0).clip(0, o - 1)
                res[name].append(np.where(tot > 0, np.maximum(values[ix, cells], floors[name]), floors[name]))
        return {k: np.stack(val + [val[0]]) for k, val in res.items()}

    e18 = run_radius(18)
    e36 = run_radius(36)
    return {k: 0.5 * e18[k] + 0.5 * e36[k] for k in floors}


def build_Composite_qc(o, sha_o):
    t1_rj_q, t1_rj_l = load_toto_variant('toto1b', 'raw_joint', o, sha_o)
    t1_aj_q, t1_aj_l = load_toto_variant('toto1b', 'asinh_joint', o, sha_o)
    t1_lj_q, t1_lj_l = load_toto_variant('toto1b', 'log_joint', o, sha_o)
    tf_r_q, tf_r_l = load_quantiles('timesfm', 'raw', o, sha_o)
    tf_l_q, tf_l_l = load_quantiles('timesfm', 'log', o, sha_o)
    tf_a_q, tf_a_l = load_gpu_variant('timesfm', 'asinh', o, sha_o)
    tg_l_q, tg_l_l = load_quantiles('t0gamma', 'log', o, sha_o)
    ch_r_q, ch_r_l = load_quantiles('chronos', 'raw', o, sha_o)

    u_grid = np.linspace(0.10, 0.90, 9)
    specs = [
        (t1_aj_q, t1_aj_l, 0.18),
        (t1_rj_q, t1_rj_l, 0.15),
        (t1_lj_q, t1_lj_l, 0.15),
        (tf_r_q, tf_r_l, 0.14),
        (tf_l_q, tf_l_l, 0.12),
        (tf_a_q, tf_a_l, 0.10),
        (tg_l_q, tg_l_l, 0.08),
        (ch_r_q, ch_r_l, 0.08),
    ]
    qc = np.zeros((9, H, CELLS))
    for q, l, w in specs:
        qc += w * np.stack([at_quantile(q, l, u) for u in u_grid], axis=0)
    return np.maximum(qc, 1.0)


def make_cell30_features(y_prefix, o, sha_o, r54, r64_br, r64_g61, r65_tb, emp):
    qc = build_Composite_qc(o, sha_o)
    v_pre = y_prefix[:o]
    clocks = np.arange(o) % 288
    p_low = np.zeros((H, CELLS))
    p_300 = np.zeros((H, CELLS))
    p_1m = np.zeros((H, CELLS))
    p_med = np.zeros((H, CELLS))
    for h in range(H):
        ch_i = (o + h) % 288
        dist = np.minimum(np.abs(clocks - ch_i), 288 - np.abs(clocks - ch_i))
        sub = v_pre[dist <= 6]
        p_low[h] = (sub < 2.2e5).mean(0)
        p_300[h] = (sub >= 3e5).mean(0)
        p_1m[h] = (sub >= 1e6).mean(0)
        p_med[h] = np.median(sub, axis=0)

    phase = (o + np.arange(H)) * 2.0 * np.pi / 288.0
    s_ph = np.broadcast_to(np.sin(phase)[:, None], (H, CELLS))
    c_ph = np.broadcast_to(np.cos(phase)[:, None], (H, CELLS))

    feats = np.stack([
        np.log1p(r64_br),
        np.log1p(qc[0]), np.log1p(qc[2]), np.log1p(qc[4]), np.log1p(qc[6]), np.log1p(qc[8]),
        np.log1p(r54) - np.log1p(r64_br),
        np.log1p(r64_g61) - np.log1p(r64_br),
        np.log1p(r65_tb) - np.log1p(r64_br),
        np.log1p(p_med) - np.log1p(r64_br),
        np.log1p(emp['m300k']) - np.log1p(r64_br),
        np.log1p(emp['m1m']) - np.log1p(r64_br),
        p_low, p_300, p_1m, s_ph, c_ph,
    ], axis=-1)
    assert np.isfinite(feats).all()
    return feats, qc, p_low, p_300, p_1m


def crossfit_cell30_tree(train_feats, train_y, train_b, target_feats):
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
        tg = np.clip(np.log(np.maximum(y_tr[:, tr_c], 1.0) / np.maximum(b_tr[:, tr_c], 1.0)), -1.0, 1.0).ravel()
        yr = y_tr[:, tr_c].ravel()
        br = b_tr[:, tr_c].ravel()
        w0 = (yr < 3e5) * (br / np.maximum(yr, 1e4))
        w0 /= max(float(w0.mean()), 1e-8)
        w3 = (yr >= 3e5) * (br / np.maximum(yr, 1.0))
        w3 /= max(float(w3.mean()), 1e-8)
        w1 = (yr >= 1e6) * (br / np.maximum(yr, 1.0))
        w1 /= max(float(w1.mean()), 1e-8)
        wm = br / max(float(br.mean()), 1e-8)
        wg = 0.08 * w0 + 0.45 * w3 + 0.37 * w1 + 0.10 * wm
        bst = lgb.train(TREE_PARAMS, lgb.Dataset(xg, label=tg, weight=wg), num_boost_round=60)
        pred_delta[:, val_c] = bst.predict(target_feats[:, val_c].reshape(-1, target_feats.shape[-1])).reshape(H, val_c.sum())
    return pred_delta


def build_r78_candidates_for_origin(timestamps, ref, r54, r56, r64_br, r64_g61, r65_br, r65_tb, emp, qc, p_low, p_300, p_1m, delta):
    w_night, w_morn, w_mid, w_eve = diurnal_weights(timestamps)

    j_300 = 0.5 * p_300 + 0.5 * (qc >= 3e5).mean(0)
    j_1m = 0.5 * p_1m + 0.5 * (qc >= 1e6).mean(0)
    s_300 = 0.55 * emp['m300k'] + 0.45 * np.maximum(qc[2], 3e5)
    s_1m = 0.55 * emp['m1m'] + 0.45 * np.maximum(qc[2], 1e6)
    s_mp = 0.55 * emp['mape'] + 0.45 * qc[2]

    g_300 = (
        np.clip((j_300 - 0.28) / 0.28, 0.0, 1.0)
        * np.clip((6.5e5 - qc[1]) / 2.5e5, 0.0, 1.0)
        * np.clip((ref - 1.5e5) / 1.0e5, 0.0, 1.0)
        * (1.0 / (1.0 + (ref / 9.0e5) ** 2))
    )
    hi_stop_1m = np.clip((1.65e6 - ref) / 5.0e5, 0.0, 1.0)
    g_1m = (
        np.clip((qc[1] - 6.0e5) / 3.0e5, 0.0, 1.0)
        * np.clip((j_1m - 0.35) / 0.25, 0.0, 1.0)
        * np.clip((ref - 8.0e5) / 2.5e5, 0.0, 1.0)
        * hi_stop_1m
    )
    g_mp = np.clip((p_low - 0.32) / 0.32, 0.0, 1.0) * (1.0 / (1.0 + (ref / 2.6e5) ** 3))

    p_hi_peak = (1.0 - w_morn) * (0.60 * r64_g61 + 0.40 * r65_tb) + w_morn * r65_br
    p_base_low = (
        w_night * (0.60 * r64_br + 0.40 * r54)
        + w_morn * (0.65 * r64_br + 0.35 * r65_br)
        + w_mid * (0.55 * r64_br + 0.45 * r54)
        + w_eve * (0.55 * r64_br + 0.45 * r56)
    )

    out = {}
    for cname, w3, w1, wmp, wt, c_hi_thr in [
        ('c30_diurnal_grand_pareto', 0.48, 0.25, 0.45, 0.28, 1.25e6),
        ('c30_diurnal_strong_relative', 0.55, 0.30, 0.50, 0.35, 1.35e6),
        ('c30_diurnal_peak_mae_rmse', 0.38, 0.20, 0.35, 0.18, 1.05e6),
    ]:
        c_hi = np.clip((ref - c_hi_thr) / (ref + c_hi_thr), 0.0, 1.0)
        p_base = (1.0 - c_hi) * p_base_low + c_hi * p_hi_peak
        p = p_base * np.exp(wt * hi_stop_1m * np.clip(0.60 * delta, -0.25, 0.25))
        p = p + w3 * g_300 * np.clip(s_300 - p, -0.25 * p, 0.35 * p)
        p = p + w1 * g_1m * np.clip(s_1m - p, -0.15 * p, 0.15 * p)
        p = np.maximum(p + wmp * g_mp * np.clip(s_mp - p, -0.32 * p, 0.20 * p), 1.0)
        assert p.shape == (H, CELLS) and np.isfinite(p).all() and (p >= 1.0).all()
        out[cname] = p
    return out


def build_1728_upstream(y_full, plan48):
    mature_1728 = [336, 625, 1150, 1439]
    all_origins = list(ORIGINS) + [1728]
    sha_1728 = sha(R48 / 'prefix_1728.csv')
    pools, quantiles, dual, r30, ref, risk_design = {}, {}, {}, {}, {}, {}

    for o in all_origins:
        sha_o = sha(R48 / f'prefix_{o}.csv')
        y_o = y_full[:o]
        experts = {}
        for model in plan48['foundations']:
            for transform in plan48['transforms']:
                q, levels = load_quantiles(model, transform, o, sha_o)
                quantiles[model, transform, o] = (q, levels)
                experts[f'{model}_{transform}_median'] = at_quantile(q, levels, 0.50)
                if model in ('timestral', 't0gamma') and transform == 'raw':
                    experts[f'{model}_raw_integral'] = integral(q, levels)
        for family in ('simple', 'legacy_multiscale'):
            parts = []
            for seed in plan48['neural_seeds']:
                d = R48 / f'gpu/neural/{family}/s{seed}/{o}'
                meta = read(d / 'complete.json')
                assert meta['max_label'] < o and meta['input_sha256'] == sha_o
                parts.append(np.load(d / 'prediction.npy'))
            experts[f'lstm_{family}'] = np.mean(parts, axis=0)
        experts['clock_mean'] = np.stack([y_o[np.arange(o) % 288 == (o + h) % 288].mean(0) for h in range(H)])
        pools[o] = np.stack([experts[n] for n in plan48['expert_pool']], -1)

        cq, cl = quantiles['chronos', 'raw', o]
        tq, tl = quantiles['timesfm', 'raw', o]
        dual[o] = 0.5 * (at_quantile(cq, cl, 0.45) + at_quantile(tq, tl, 0.45))
        prior = mature_1728 if o == 1728 else [s for s in ORIGINS if s + H <= o and s in (336, 625, 1150)]
        err = np.concatenate([dual[s] - y_o[s:s + H] for s in prior]) if prior else y_o[288:o] - y_o[:o - 288]
        scales = np.array([abs(err).mean(), np.sqrt(np.mean(err ** 2))]).clip(1.0)
        lq, ll = quantiles['timesfm', 'log', o]
        r30[o] = 0.75 * dual[o] + 0.25 * decision(lq, scales, 0.25)
        risk_design[o] = gate_basis(r30[o], pools[o], 'flow_worst_day')

        if o < 1728:
            ref[o] = np.load(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy')
        else:
            p_ref = r30[1728].copy()
            dim = risk_design[1728].shape[-1]
            for group in range(5):
                dest = np.arange(30) % 5 == group
                tr = ~dest
                blocks = [
                    (y_full[s:s + H, tr].ravel() / 1e6, r30[s][:, tr].ravel() / 1e6, risk_design[s][:, tr].reshape(-1, dim))
                    for s in mature_1728
                ]
                model = gate_fit(blocks, 'flow_worst_day', pools[1728].shape[-1])
                p_ref[:, dest] += 1e6 * (risk_design[1728][:, dest] @ np.array(model['weights']))
            ref[1728] = p_ref

    plan50 = read(R50 / 'plan.json')
    xs50 = {o: make_features(y_full[:o], o, ref[o], pools[o]) for o in (*mature_1728, 1728)}
    r50_1728 = {}
    for k in ('joint', 'mean', 'median'):
        p_k = ref[1728].copy()
        for group in range(5):
            dest = np.arange(30) % 5 == group
            tr = ~dest
            x_tr = np.concatenate([xs50[s][:, tr] for s in mature_1728])
            y_tr = np.concatenate([y_full[s:s + H, tr] for s in mature_1728])
            b_tr = np.concatenate([ref[s][:, tr] for s in mature_1728])
            booster = train_model(x_tr, y_tr, b_tr, k, plan50)
            raw = booster.predict(xs50[1728][:, dest].reshape(-1, x_tr.shape[-1]))
            delta = raw.reshape(H, dest.sum()) * 1e6
            p_k[:, dest] += np.clip(0.25 * delta, -0.15 * ref[1728][:, dest], 0.15 * ref[1728][:, dest])
        r50_1728[k] = p_k

    scales_1728 = prefix_scales(y_full, 1728)
    deciles_1728 = load_composite_deciles(1728, sha_1728)
    p_b_1728, _ = five_metric_bayes_decision(deciles_1728, scales_1728, 2.0)
    d2_50_1728 = decision(deciles_1728, np.array([scales_1728['s_mae'], scales_1728['s_rmse']]), 0.50)
    p_low_54 = 0.70 * p_b_1728 + 0.30 * r50_1728['joint']
    c_hi_54 = np.clip((ref[1728] - 8e5) / (ref[1728] + 1e6), 0.0, 1.0)
    r54_1728 = p_low_54 + 0.35 * c_hi_54 * (d2_50_1728 - p_low_54)

    c55, _ = build_r55(1728, sha_1728, ref[1728], r50_1728['joint'], r50_1728['mean'])
    c56, _ = build_r56(y_full, 1728, r54_1728, c55['adaptive_tree_hybrid'], c55['adaptive_strong_tail'])
    c57, _ = build_r57(y_full, 1728, sha_1728, ref[1728], r54_1728, r50_1728['joint'], r50_1728['mean'])
    c58, _ = build_r58(y_full, 1728, sha_1728, ref[1728], r50_1728['joint'], r50_1728['median'], r50_1728['mean'])
    c59 = build_r59(r54_1728, c56['fourier_r54_bridge'], c57['dual_regime_600k'], c58['consensus_trim7_tail45'])
    c60 = build_r60(1728, sha_1728, ref[1728], c59['pareto_bridge_50_50'], c59['pareto_tri_40_30_30'])
    c61, _, _ = build_r61(y_full, 1728, ref[1728], c56['fourier_r54_bridge'], c59['pareto_bridge_50_50'], c60['gpu_gated_pareto'])
    c64 = build_r64(1728, sha_1728, ref[1728], c56['fourier_r54_bridge'], c60['gpu_gated_pareto'], c61['cal_gpu_pareto_25'])
    c65 = build_r65(1728, sha_1728, ref[1728], c64['toto2_r56_bridge'], c64['toto2_gated_r60'], c64['toto2_gated_r61'])
    return dict(
        ref=ref[1728],
        r54=r54_1728,
        r56=c56['fourier_r54_bridge'],
        r64_br=c64['toto2_r56_bridge'],
        r64_g61=c64['toto2_gated_r61'],
        r65_br=c65['grand_pareto_br_g60'],
        r65_tb=c65['grand_pareto_tail_boost'],
    )


def run():
    register()
    tr_df = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    test_template = pd.read_csv(ROOT / 'data/cell30/cell_30_test.csv')
    y_full = tr_df.iloc[:, 1:].to_numpy(float)
    plan48 = read(R48 / 'plan.json')

    emp_cache = {o: empirical_cell30_pair(y_full, o) for o in (*ORIGINS, 1728)}
    feats_all, qc_all, plow_all, p300_all, p1m_all = {}, {}, {}, {}, {}
    r54_all, r56_all, r64_br_all, r64_g61_all, r65_br_all, r65_tb_all, ref_all = {}, {}, {}, {}, {}, {}, {}

    for o in ORIGINS:
        sha_o = sha(R48 / f'prefix_{o}.csv')
        ref_all[o] = np.load(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy')
        r54_all[o] = np.load(R54 / f'predictions/{o}/ultra_high_35.npy')
        r56_all[o] = np.load(R56 / f'predictions/{o}/fourier_r54_bridge.npy')
        r64_br_all[o] = np.load(R64 / f'predictions/{o}/toto2_r56_bridge.npy')
        r64_g61_all[o] = np.load(R64 / f'predictions/{o}/toto2_gated_r61.npy')
        r65_br_all[o] = np.load(R65 / f'predictions/{o}/grand_pareto_br_g60.npy')
        r65_tb_all[o] = np.load(R65 / f'predictions/{o}/grand_pareto_tail_boost.npy')
        feats_all[o], qc_all[o], plow_all[o], p300_all[o], p1m_all[o] = make_cell30_features(
            y_full[:o], o, sha_o, r54_all[o], r64_br_all[o], r64_g61_all[o], r65_tb_all[o], emp_cache[o]
        )

    cands_by_o = {}
    for o in ORIGINS:
        past = [s for s in ORIGINS if s + H <= o and s >= 336]
        delta_o = crossfit_cell30_tree(
            [feats_all[s] for s in past],
            [y_full[s:s + H] for s in past],
            [r64_br_all[s] for s in past],
            feats_all[o],
        )
        cands_by_o[o] = build_r78_candidates_for_origin(
            tr_df.iloc[o:o + H, 0], ref_all[o], r54_all[o], r56_all[o],
            r64_br_all[o], r64_g61_all[o], r65_br_all[o], r65_tb_all[o],
            emp_cache[o], qc_all[o], plow_all[o], p300_all[o], p1m_all[o], delta_o
        )
        for cname, arr in cands_by_o[o].items():
            p_dir = OUT / f'predictions/{o}'
            p_dir.mkdir(parents=True, exist_ok=True)
            np.save(p_dir / f'{cname}.npy', arr)

    # Evaluate on OUTER (861, 1150, 1439) and ALL 5 windows (336, 625, 861, 1150, 1439):
    ys_out = np.concatenate([y_full[o:o + H] for o in OUTER], 0)
    refs_out = np.concatenate([ref_all[o] for o in OUTER], 0)
    bs_out = metrics(ys_out, refs_out)

    ys_all5 = np.concatenate([y_full[o:o + H] for o in ORIGINS], 0)
    refs_all5 = np.concatenate([ref_all[o] for o in ORIGINS], 0)
    bs_all5 = metrics(ys_all5, refs_all5)

    outer_rows = [dict(model='R45_style_causal_rebuild', **dict(zip(METRICS, bs_out)))]
    outer_comps = []
    all5_comps = []

    for cname in CANDIDATES:
        arr_out = np.concatenate([cands_by_o[o][cname] for o in OUTER], 0)
        s_out = metrics(ys_out, arr_out)
        outer_rows.append(dict(model=cname, **dict(zip(METRICS, s_out))))
        rat_out = s_out / bs_out
        red_out = 100.0 * (1.0 - rat_out)
        win_counts = [int((metrics(y_full[o:o + H], cands_by_o[o][cname]) < metrics(y_full[o:o + H], ref_all[o])).sum()) for o in OUTER]
        outer_comps.append(dict(
            model=cname,
            reductions_pct_vs_R45=dict(zip(METRICS, red_out.tolist())),
            mean_reduction_pct_vs_R45=float(red_out.mean()),
            all_five_improved=bool((rat_out < 1.0).all()),
            window_improved_counts=win_counts,
        ))

        arr_all5 = np.concatenate([cands_by_o[o][cname] for o in ORIGINS], 0)
        s_all5 = metrics(ys_all5, arr_all5)
        rat_all5 = s_all5 / bs_all5
        red_all5 = 100.0 * (1.0 - rat_all5)
        all5_comps.append(dict(
            model=cname,
            metrics=dict(zip(METRICS, s_all5.tolist())),
            reductions_pct_vs_R45=dict(zip(METRICS, red_all5.tolist())),
            mean_reduction_pct_vs_R45=float(red_all5.mean()),
            all_five_improved=bool((rat_all5 < 1.0).all()),
        ))

    # Build formal origin=1728 predictions and export submissions:
    up1728 = build_1728_upstream(y_full, plan48)
    sha_1728 = sha(R48 / 'prefix_1728.csv')
    f1728, qc1728, plow1728, p300_1728, p1m_1728 = make_cell30_features(
        y_full, 1728, sha_1728, up1728['r54'], up1728['r64_br'], up1728['r64_g61'], up1728['r65_tb'], emp_cache[1728]
    )
    mature_1728 = (336, 625, 1150, 1439)
    delta_1728 = crossfit_cell30_tree(
        [feats_all[s] for s in mature_1728],
        [y_full[s:s + H] for s in mature_1728],
        [r64_br_all[s] for s in mature_1728],
        f1728,
    )
    cands_1728 = build_r78_candidates_for_origin(
        test_template.iloc[:, 0], up1728['ref'], up1728['r54'], up1728['r56'],
        up1728['r64_br'], up1728['r64_g61'], up1728['r65_br'], up1728['r65_tb'],
        emp_cache[1728], qc1728, plow1728, p300_1728, p1m_1728, delta_1728
    )

    r45_sub = np.load(R45_DIR / 'predictions/protected_consensus_boost/prediction_1728.npy')
    r36_1728 = np.load(R36_DIR / 'flow_worst_day/prediction_1728.npy')
    weekend_delta = r45_sub - r36_1728
    np.testing.assert_array_equal(weekend_delta[:2], 0.0)

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('cell30_R78_DIURNAL_FOUR_ZONE_GRAND_PARETO.csv', cands_1728['c30_diurnal_grand_pareto']),
        ('cell30_R78_DIURNAL_FOUR_ZONE_WEEKEND_ADAPTED.csv', np.maximum(cands_1728['c30_diurnal_grand_pareto'] + weekend_delta, 1.0)),
        ('cell30_R78_DIURNAL_STRONG_RELATIVE.csv', cands_1728['c30_diurnal_strong_relative']),
        ('cell30_R78_DIURNAL_PEAK_MAE_RMSE.csv', cands_1728['c30_diurnal_peak_mae_rmse']),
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
    print('=== CELL 30 OUTER 3 WINDOWS (861, 1150, 1439) ===')
    print(pd.DataFrame(outer_rows).to_string(index=False))
    print(pd.DataFrame(outer_comps).to_string(index=False))
    print('=== CELL 30 ALL 5 WINDOWS (336, 625, 861, 1150, 1439) ===')
    print(pd.DataFrame(all5_comps).to_string(index=False))


if __name__ == '__main__':
    run()

