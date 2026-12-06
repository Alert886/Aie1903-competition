"""Build formal origin=1728 competition CSVs for R64/R65 and weekend-adapted R45+R64/R65."""
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, r"Z:\Allen's document\大二\AIE1903\数据竞赛\portal_routes_20261031")
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, H, OUT as R48
from round48_fit import load_quantiles
from round41_fit import at_quantile, integral
from round30_decisions import decision
from round36_robust import basis as gate_basis, fit as gate_fit
from round50_state_trees import make_features, train_model, OUT as R50
from round52_five_metric_bayes import prefix_scales, five_metric_bayes_decision, load_composite_deciles
from round55_mae_rmse_regime_quantile import build_candidates_for_origin as build_r55
from round56_fourier_regime_hybrid import build_candidates_for_origin as build_r56
from round57_dual_regime_fourier_integral import build_candidates_for_origin as build_r57
from round58_consensus_tail_booster import build_candidates_for_origin as build_r58
from round59_pareto_bridge_and_bound import build_candidates_for_origin as build_r59
from round60_gpu_representations import build_candidates_for_origin as build_r60
from round61_cell_scale_calibrated_gpu_pareto import build_candidates_for_origin as build_r61
from round64_toto2_t0beta_families import build_candidates_for_origin as build_r64
from round65_seven_family_grand_pareto import build_candidates_for_origin as build_r65, OUT as R65

R45_DIR = ROOT.parent / 'round45_cell30_consensus_fusion_20261104'
R36_DIR = ROOT.parent / 'round36_cell30_robust_20261103'


def main():
    train_df = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    test_template = pd.read_csv(ROOT / 'data/cell30/cell_30_test.csv')
    y_full = train_df.iloc[:, 1:].to_numpy(float)
    assert y_full.shape == (1728, 30) and test_template.shape == (289, 31)

    plan48 = read(R48 / 'plan.json')
    sha_1728 = sha(R48 / 'prefix_1728.csv')
    all_origins = list(ORIGINS) + [1728]
    mature_1728 = [336, 625, 1150, 1439]
    assert all(s + H <= 1728 for s in mature_1728)
    assert all(b >= a + H for a, b in zip(mature_1728, mature_1728[1:]))

    # 1. Build expert pool & R30 / R45_style_causal_rebuild at all origins including 1728:
    pools = {}
    quantiles = {}
    dual = {}
    r30 = {}
    ref = {}
    risk_design = {}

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
            assert np.isfinite(p_ref).all() and (p_ref >= 0).all()
            ref[1728] = p_ref

    # 2. Build R50 state-interaction trees (joint, mean, median) at origin=1728:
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
        assert np.isfinite(p_k).all() and (p_k >= 0).all()
        r50_1728[k] = p_k

    # 3. Build R54 ultra_high_35 at origin=1728:
    scales_1728 = prefix_scales(y_full, 1728)
    deciles_1728 = load_composite_deciles(1728, sha_1728)
    p_b_1728, _ = five_metric_bayes_decision(deciles_1728, scales_1728, 2.0)
    d2_50_1728 = decision(deciles_1728, np.array([scales_1728['s_mae'], scales_1728['s_rmse']]), 0.50)
    p_low_54 = 0.70 * p_b_1728 + 0.30 * r50_1728['joint']
    c_hi_54 = np.clip((ref[1728] - 8e5) / (ref[1728] + 1e6), 0.0, 1.0)
    r54_uh35_1728 = p_low_54 + 0.35 * c_hi_54 * (d2_50_1728 - p_low_54)

    # 4. Build R55, R56, R57, R58, R59, R60, R61, R64, R65 at origin=1728:
    c55, _ = build_r55(1728, sha_1728, ref[1728], r50_1728['joint'], r50_1728['mean'])
    c56, _ = build_r56(y_full, 1728, r54_uh35_1728, c55['adaptive_tree_hybrid'], c55['adaptive_strong_tail'])
    c57, _ = build_r57(y_full, 1728, sha_1728, ref[1728], r54_uh35_1728, r50_1728['joint'], r50_1728['mean'])
    c58, _ = build_r58(y_full, 1728, sha_1728, ref[1728], r50_1728['joint'], r50_1728['median'], r50_1728['mean'])
    c59 = build_r59(r54_uh35_1728, c56['fourier_r54_bridge'], c57['dual_regime_600k'], c58['consensus_trim7_tail45'])
    c60 = build_r60(1728, sha_1728, ref[1728], c59['pareto_bridge_50_50'], c59['pareto_tri_40_30_30'])
    c61, _, _ = build_r61(y_full, 1728, ref[1728], c56['fourier_r54_bridge'], c59['pareto_bridge_50_50'], c60['gpu_gated_pareto'])
    c64 = build_r64(1728, sha_1728, ref[1728], c56['fourier_r54_bridge'], c60['gpu_gated_pareto'], c61['cal_gpu_pareto_25'])
    c65 = build_r65(1728, sha_1728, ref[1728], c64['toto2_r56_bridge'], c64['toto2_gated_r60'], c64['toto2_gated_r61'])

    # 5. Also build Saturday weekend-adapted version (applying the exact R44/R45 weekend delta on Saturday rows 2..288):
    r45_sub = np.load(R45_DIR / 'predictions/protected_consensus_boost/prediction_1728.npy')
    r36_1728 = np.load(R36_DIR / 'flow_worst_day/prediction_1728.npy')
    weekend_delta = r45_sub - r36_1728  # zero on Friday rows 0..1, weekend consensus adjustment on Saturday rows 2..288
    np.testing.assert_array_equal(weekend_delta[:2], 0.0)

    r65_sel_1728 = c65['grand_pareto_br_g61']
    r64_5m_1728 = c64['toto2_r56_bridge']
    r65_weekend_adapted = np.maximum(r65_sel_1728 + weekend_delta, 0.0)
    r64_weekend_adapted = np.maximum(r64_5m_1728 + weekend_delta, 0.0)

    sub_dir = R65 / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)
    exports = [
        ('cell30_R65_SEVEN_FAMILY_GRAND_PARETO_WEEKEND_ADAPTED.csv', r65_weekend_adapted),
        ('cell30_R64_TOTO2_FIVE_METRIC_BRIDGE_WEEKEND_ADAPTED.csv', r64_weekend_adapted),
        ('cell30_R65_SEVEN_FAMILY_GRAND_PARETO_PURE_CAUSAL.csv', r65_sel_1728),
    ]
    manifest = []
    for fname, arr in exports:
        assert arr.shape == (289, 30) and np.isfinite(arr).all() and (arr >= 0).all()
        df_out = pd.DataFrame(arr, columns=test_template.columns[1:])
        df_out.insert(0, test_template.columns[0], test_template.iloc[:, 0])
        out_path = sub_dir / fname
        df_out.to_csv(out_path, index=False, float_format='%.10f')
        # Also copy to top-level competition folder for immediate access
        top_path = ROOT.parent / fname
        df_out.to_csv(top_path, index=False, float_format='%.10f')
        check = pd.read_csv(out_path)
        assert check.shape == (289, 31) and list(check) == list(test_template) and check.iloc[:, 0].equals(test_template.iloc[:, 0])
        assert np.isfinite(check.iloc[:, 1:].to_numpy(float)).all() and (check.iloc[:, 1:].to_numpy(float) >= 0).all()
        manifest.append(dict(
            file=fname,
            path=str(top_path),
            sha256=sha(out_path),
            mean_flow=float(arr.mean()),
            mean_abs_diff_vs_R45_csv=float(np.abs(arr - r45_sub).mean()),
        ))
        print('EXPORTED', fname, 'sha256=', sha(out_path)[:16], 'mean=', round(float(arr.mean()), 2), flush=True)

    write(sub_dir / 'manifest.json', dict(exports=manifest, automatic_submission=False))


if __name__ == '__main__':
    main()
