"""Causal isolation, 8-hour Sunday dev sanitization, and submission verification tests for Round 83 Cell 30."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read, sha
from round48_plan import H, OUT as R48
from round56_fourier_regime_hybrid import OUT as R56
from round60_gpu_representations import OUT as R60
from round61_cell_scale_calibrated_gpu_pareto import OUT as R61
from round64_toto2_t0beta_families import OUT as R64
from round65_seven_family_grand_pareto import OUT as R65
from round78_cell30_diurnal_four_zone import OUT as R78
from round82_sunday_8h_dev_16h_upweighted import get_sunday_split_masks
from round83_cell30_sunday16h_upweighted import OUT, build_r83_cell30_for_origin


def test_r83_cell30_causality_and_sunday_isolation():
    plan = read(OUT / 'plan.json')
    ev = read(OUT / 'evaluation.json')
    assert plan['no_current_or_future_labels'] is True
    assert plan['no_sunday_dev_leakage'] is True
    assert ev['automatic_submission'] is False

    outer_comps = {c['model']: c for c in ev['outer_3window_comparisons']}
    all5_comps = {c['model']: c for c in ev['all_5window_comparisons']}
    for m in ('c30_r83_sunday16h_grand_pareto', 'c30_r83_sunday16h_strong_relative', 'c30_r83_sunday16h_peak_mae_rmse'):
        assert outer_comps[m]['all_five_improved_vs_R81'] is True
        assert outer_comps[m]['all_five_improved_vs_R45'] is True
        assert outer_comps[m]['mean_reduction_pct_vs_R45'] >= 1.59
        assert all5_comps[m]['all_five_improved_vs_R81'] is True
        assert all5_comps[m]['all_five_improved_vs_R45'] is True
        assert all5_comps[m]['mean_reduction_pct_vs_R45'] >= 2.13

    full_df = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    ts_1439 = full_df.iloc[1439:1439 + H, 0]
    y_full = full_df.iloc[:, 1:].to_numpy(float)

    sun_idx, _, dev_mask_288, train_sun_mask_288 = get_sunday_split_masks(full_df.iloc[:, 0])
    train_sun_global_idx = sun_idx[train_sun_mask_288]
    dev_sun_global_idx = sun_idx[dev_mask_288]

    # Corrupted array: corrupt BOTH future rows y[1439:] AND the 8-hour Sunday dev rows dev_sun_global_idx!
    y_mut = y_full.copy()
    y_mut[1439:] = 9.99e11
    y_mut[dev_sun_global_idx] = 8.88e11

    sha_1439 = sha(R48 / 'prefix_1439.csv')
    ref = np.load(R48 / 'predictions/1439/R45_style_causal_rebuild.npy')
    r78 = np.load(R78 / 'predictions/1439/c30_diurnal_grand_pareto.npy')
    r56 = np.load(R56 / 'predictions/1439/fourier_r54_bridge.npy')
    r60 = np.load(R60 / 'predictions/1439/gpu_gated_pareto.npy')
    r61 = np.load(R61 / 'predictions/1439/cal_gpu_pareto_25.npy')
    r64_br = np.load(R64 / 'predictions/1439/toto2_r56_bridge.npy')
    r65_g61 = np.load(R65 / 'predictions/1439/grand_pareto_br_g61.npy')

    out_c = build_r83_cell30_for_origin(
        y_full, 1439, sha_1439, ts_1439, r78, ref, r56, r60, r61, r64_br, r65_g61,
        train_sun_global_idx, dev_sun_global_idx, w_sun=4.0
    )
    out_m = build_r83_cell30_for_origin(
        y_mut, 1439, sha_1439, ts_1439, r78, ref, r56, r60, r61, r64_br, r65_g61,
        train_sun_global_idx, dev_sun_global_idx, w_sun=4.0
    )
    for k in out_c:
        assert np.array_equal(out_c[k], out_m[k]), f'Leakage detected in {k}'

    test_template = pd.read_csv(ROOT / 'data/cell30/cell_30_test.csv')
    for item in ev['exports']:
        df_sub = pd.read_csv(item['path'])
        assert df_sub.shape == (289, 31)
        assert list(df_sub.columns) == list(test_template.columns)
        assert df_sub.iloc[:, 0].equals(test_template.iloc[:, 0])
        vals = df_sub.iloc[:, 1:].to_numpy(float)
        assert np.isfinite(vals).all() and (vals >= 1.0).all()
        assert item['q90_flow'] >= 2.25e6
    print('ALL R83 CELL30 CAUSALITY, 8H-SUNDAY-DEV ISOLATION & SUBMISSION CHECKS PASSED')


if __name__ == '__main__':
    test_r83_cell30_causality_and_sunday_isolation()
