"""Round 66–70: Grid 273 Sunday Development Holdout, Forward Prefix Validation & Formal Submission Export."""
import argparse
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read, write, sha
from round41_fit import at_quantile, integral
from round30_decisions import decision
from round36_robust import fit as gate_fit
from round17_specialists import empirical

OUT = ROOT.parent / 'round66_grid273_sunday_protocol_20261104'
G66 = OUT / 'gpu'
R16 = ROOT.parent / 'round16_grid273_20261102'
R17 = ROOT.parent / 'round17_specialists_20261103'
R24 = ROOT.parent / 'round24_dual_20261103'
H = 289
CELLS = 273
GRID_METRICS = ('MAE', 'RMSE', 'MAPE', 'MAPE_ge_10000', 'MAPE_ge_100000')
WK_ORIGINS = (576, 865, 1440)
FWD_ORIGINS = (336, 625, 861, 1150, 1439, 1728)
FWD_OUTER = (861, 1150, 1439)
CANDIDATES = ('grand_pareto_5m', 'peak_boost_500k', 'peak_boost_350k')


def grid_metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    assert y.shape == p.shape and np.isfinite(y).all() and np.isfinite(p).all() and (p >= 0).all()
    e = np.abs(y - p)
    mae = float(e.mean())
    rmse = float(np.sqrt(np.mean(e * e)))
    m0 = y > 0
    m1 = y >= 1e4
    m2 = y >= 1e5
    return np.array([
        mae,
        rmse,
        float(100.0 * np.mean(e[m0] / y[m0])),
        float(100.0 * np.mean(e[m1] / y[m1])),
        float(100.0 * np.mean(e[m2] / y[m2])),
    ])


def load_q(tag, fam, tr, o):
    folder = G66 / f'foundation/{tag}/{fam}/{tr}/{o}'
    meta = read(folder / 'complete.json')
    assert meta['max_observation'] == o - 1
    q = np.load(folder / 'quantiles.npy')
    l = np.asarray(meta['levels'], float)
    assert q.shape == (len(l), H, CELLS) and np.isfinite(q).all() and (q >= 0).all()
    return q, l


def cbasis(indices, harmonics=6):
    ph = np.asarray(indices, float) * 2.0 * np.pi / 288.0
    return np.column_stack([np.ones(len(ph)), *[f(k * ph) for k in range(1, harmonics + 1) for f in (np.sin, np.cos)]])


def causal_fourier(y_prefix, o, tag):
    cutoff = min(o, len(y_prefix))
    wk_start = 0 if tag == 'wk' else (290 if cutoff > 578 else 0)
    idx_tr = np.arange(wk_start, cutoff)
    x_tr = cbasis(idx_tr, 6)
    x_fu = cbasis(np.arange(o, o + H), 6)
    n_tr = len(idx_tr)
    gram = x_tr.T @ x_tr / n_tr + np.diag([0.0] + [0.01] * 12)
    cap = 3.0 * y_prefix[:cutoff].max(0)

    coef_log = np.linalg.solve(gram, x_tr.T @ np.log1p(y_prefix[wk_start:cutoff]) / n_tr)
    f_log = np.expm1(np.clip(x_fu @ coef_log, 0.0, np.log1p(cap)))

    sc = np.maximum(y_prefix[wk_start:cutoff].mean(0), 1.0)
    coef_asinh = np.linalg.solve(gram, x_tr.T @ np.arcsinh(y_prefix[wk_start:cutoff] / sc) / n_tr)
    f_asinh = np.clip(np.maximum(np.sinh(x_fu @ coef_asinh) * sc, 0.0), 0.0, cap)
    return f_log, f_asinh


def build_branches(tag, y_prefix, o):
    cutoff = min(o, len(y_prefix))
    cq, cl = load_q(tag, 'chronos', 'raw', o)
    tq, tl = load_q(tag, 'timesfm', 'raw', o)
    tlq, tll = load_q(tag, 'timesfm', 'log', o)
    taq, tal = load_q(tag, 'timesfm', 'asinh', o)
    t1_rj_q, t1_rj_l = load_q(tag, 'toto1b', 'raw_joint', o)
    t1_aj_q, t1_aj_l = load_q(tag, 'toto1b', 'asinh_joint', o)
    t1_lj_q, t1_lj_l = load_q(tag, 'toto1b', 'log_joint', o)

    early_dual = 0.5 * (at_quantile(cq, cl, 0.45) + at_quantile(tq, tl, 0.45))
    err = y_prefix[288:cutoff] - y_prefix[:cutoff - 288]
    scales = np.array([np.abs(err).mean(), np.sqrt(np.mean(err ** 2))]).clip(1.0)
    r30_refit = 0.75 * early_dual + 0.25 * decision(tlq, scales, 0.25)

    f_log, f_asinh = causal_fourier(y_prefix, o, tag)
    emp36 = empirical(y_prefix, cutoff, 36)
    m_emp = emp36['mape']

    levels = np.arange(1, 10) / 10
    comp_dec = 0.45 * t1_aj_q + 0.30 * t1_rj_q + 0.25 * taq
    p_comp48 = at_quantile(comp_dec, levels, 0.48)
    p_comp50 = at_quantile(comp_dec, levels, 0.50)
    t1_lj50 = at_quantile(t1_lj_q, t1_lj_l, 0.50)
    t1_lj_int = integral(t1_lj_q, t1_lj_l)
    t1_aj_int = integral(t1_aj_q, t1_aj_l)
    ch_r45 = at_quantile(cq, cl, 0.45)
    ch_r50 = at_quantile(cq, cl, 0.50)

    m3 = 0.50 * p_comp50 + 0.15 * t1_lj50 + 0.15 * ch_r45 + 0.20 * f_log
    g_mid = np.clip((p_comp50 - 3e4) / (p_comp50 + 6e4), 0.0, 1.0)
    m5 = (1.0 - g_mid) * p_comp48 + g_mid * (0.45 * p_comp50 + 0.15 * t1_lj50 + 0.15 * ch_r50 + 0.25 * f_log)
    p_base = 0.40 * m3 + 0.60 * m5

    p_peak = 0.35 * t1_lj_int + 0.25 * t1_aj_int + 0.20 * ch_r50 + 0.20 * f_asinh
    c_500 = np.clip((p_base - 5e5) / (p_base + 5e5), 0.0, 1.0)
    c_350 = np.clip((p_base - 3.5e5) / (p_base + 3.5e5), 0.0, 1.0)

    def apply_micro(p_arr):
        w_m = 1.0 / (1.0 + (p_arr / 1000.0) ** 4)
        res = np.maximum((1.0 - w_m) * p_arr + w_m * m_emp, 1.0)
        assert res.shape == (H, CELLS) and np.isfinite(res).all() and (res >= 1.0).all()
        return res

    out = {
        'early_dual_foundation': np.maximum(early_dual, 1.0),
        'R30_style_refit': np.maximum(r30_refit, 1.0),
        'grand_pareto_5m': apply_micro(p_base),
        'peak_boost_500k': apply_micro(p_base + 0.35 * c_500 * (p_peak - p_base)),
        'peak_boost_350k': apply_micro(p_base + 0.50 * c_350 * (p_peak - p_base)),
    }
    return out


def run_all():
    assert not (OUT / 'evaluation.json').exists(), 'Already evaluated.'
    wk_df = pd.read_csv(OUT / 'weekday_train.csv')
    sun_df = pd.read_csv(OUT / 'sunday_development_LOCAL_ONLY.csv')
    full_df = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
    test_template = pd.read_csv(ROOT / 'data/grid273/grid_test.csv')

    y_wk = wk_df.iloc[:, 1:].to_numpy(float)
    y_sun = sun_df.iloc[:, 1:].to_numpy(float)
    y_full = full_df.iloc[:, 1:].to_numpy(float)

    # 1. Weekday-only & Sunday development evaluation:
    wk_preds = {}
    for o in WK_ORIGINS:
        wk_preds[o] = build_branches('wk', y_wk, o)
        folder = OUT / f'predictions/wk/{o}'
        folder.mkdir(parents=True, exist_ok=True)
        for name, arr in wk_preds[o].items():
            np.save(folder / f'{name}.npy', arr)

    sun_rows = []
    sun_comparisons = []
    bs_dual_sun = grid_metrics(y_sun, wk_preds[1440]['early_dual_foundation'][:288])
    bs_r30_sun = grid_metrics(y_sun, wk_preds[1440]['R30_style_refit'][:288])
    for name, arr in wk_preds[1440].items():
        s = grid_metrics(y_sun, arr[:288])
        sun_rows.append(dict(model=name, **dict(zip(GRID_METRICS, s))))
        rd = s / bs_dual_sun
        rr = s / bs_r30_sun
        sun_comparisons.append(dict(
            model=name,
            vs_early_dual_pct=dict(zip(GRID_METRICS, (100.0 * (1.0 - rd)).tolist())),
            vs_early_dual_mean_reduction_pct=float(100.0 * (1.0 - rd.mean())),
            vs_r30_refit_pct=dict(zip(GRID_METRICS, (100.0 * (1.0 - rr)).tolist())),
            vs_r30_refit_mean_reduction_pct=float(100.0 * (1.0 - rr.mean())),
        ))

    # 2. Forward prefix evaluation (336, 625, 861, 1150, 1439, 1728):
    fwd_preds = {}
    for o in FWD_ORIGINS:
        fwd_preds[o] = build_branches('fwd', y_full[:o], o)
        folder = OUT / f'predictions/fwd/{o}'
        folder.mkdir(parents=True, exist_ok=True)
        for name, arr in fwd_preds[o].items():
            np.save(folder / f'{name}.npy', arr)

    # Evaluate pooled outer 3 windows (861, 1150, 1439) and all 5 windows (336..1439):
    fwd_summary = {}
    for label, os_list in [('outer_3_windows', FWD_OUTER), ('all_5_windows', FWD_ORIGINS[:-1])]:
        yt = np.concatenate([y_full[o:o + H] for o in os_list])
        b_dual = grid_metrics(yt, np.concatenate([fwd_preds[o]['early_dual_foundation'] for o in os_list]))
        b_r30 = grid_metrics(yt, np.concatenate([fwd_preds[o]['R30_style_refit'] for o in os_list]))
        rows_l = []
        for name in fwd_preds[861]:
            p_cat = np.concatenate([fwd_preds[o][name] for o in os_list])
            s = grid_metrics(yt, p_cat)
            rd = s / b_dual
            rr = s / b_r30
            rows_l.append(dict(
                model=name,
                metrics=dict(zip(GRID_METRICS, s.tolist())),
                vs_early_dual_reduction_pct=dict(zip(GRID_METRICS, (100.0 * (1.0 - rd)).tolist())),
                vs_early_dual_mean_reduction_pct=float(100.0 * (1.0 - rd.mean())),
                vs_r30_reduction_pct=dict(zip(GRID_METRICS, (100.0 * (1.0 - rr)).tolist())),
                vs_r30_mean_reduction_pct=float(100.0 * (1.0 - rr.mean())),
            ))
        fwd_summary[label] = rows_l

    # 3. Export formal origin=1728 competition CSVs:
    # (a) Pure Grand Pareto 5-metric champion from R66-R70
    p_grand_1728 = fwd_preds[1728]['grand_pareto_5m']
    p_peak500_1728 = fwd_preds[1728]['peak_boost_500k']
    # (b) Hybrid with incumbent Round 16 / Round 24 at origin=1728 (preserving R16's micro-flow calibration while injecting Toto-2-1B + TimesFM-asinh + Fourier + R24 on mid/high flow):
    r16_1728 = np.load(R16 / 'support/regime_blocks_p0.001_clock_support/prediction_1728.npy')
    r24_1728 = np.load(R24 / 'runs/adaptive_scale1_l20.005/prediction_1728.npy')
    r17_mape_1728 = np.load(R17 / 'shrinkage/mape/prediction_1728.npy')
    w_micro_16 = 1.0 / (1.0 + (r16_1728 / 1200.0) ** 4)
    p_incumbent_bridge_1728 = np.maximum(
        (1.0 - w_micro_16) * (0.45 * p_peak500_1728 + 0.35 * r16_1728 + 0.20 * r24_1728) + w_micro_16 * r17_mape_1728,
        1.0,
    )

    sub_dir = OUT / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('grid273_R70_SEVEN_FAMILY_GRAND_PARETO.csv', p_grand_1728),
        ('grid273_R70_PEAK_BOOST_500K.csv', p_peak500_1728),
        ('grid273_R70_INCUMBENT_TOTO2_BRIDGE.csv', p_incumbent_bridge_1728),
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
        print('EXPORTED_GRID273', fname, 'sha256=', sha(out_path)[:16], flush=True)

    pd.DataFrame(sun_rows).to_csv(OUT / 'sunday_development_metrics.csv', index=False)
    write(OUT / 'evaluation.json', dict(
        sunday_development_metrics=sun_rows,
        sunday_comparisons=sun_comparisons,
        forward_summary=fwd_summary,
        exports=manifest,
        sunday_uploaded_to_server=False,
        automatic_submission=False,
    ))
    print(pd.DataFrame(sun_rows).to_string(index=False))


if __name__ == '__main__':
    run_all()
