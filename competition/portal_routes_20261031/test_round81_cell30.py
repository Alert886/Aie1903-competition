"""Causal isolation, 8-phase partition of unity, and submission verification tests for Round 81 Cell 30."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read, sha
from round48_plan import H, OUT as R48
from round56_fourier_regime_hybrid import OUT as R56
from round60_gpu_representations import OUT as R60
from round61_cell_scale_calibrated_gpu_pareto import OUT as R61
from round64_toto2_t0beta_families import OUT as R64
from round65_seven_family_grand_pareto import OUT as R65
from round78_cell30_diurnal_four_zone import OUT as R78, empirical_cell30_pair
from round81_cell30_eight_phase import OUT, eight_phase_weights, build_r81_for_origin


def test_r81_cell30_causality_and_exports():
    plan = read(OUT / 'plan.json')
    ev = read(OUT / 'evaluation.json')
    assert plan['no_current_or_future_labels'] is True
    assert ev['automatic_submission'] is False

    outer_comps = {c['model']: c for c in ev['outer_3window_comparisons']}
    all5_comps = {c['model']: c for c in ev['all_5window_comparisons']}
    for m in ('c30_r81_eight_phase_grand_pareto', 'c30_r81_eight_phase_ultra_relative', 'c30_r81_eight_phase_ultra_mae_rmse'):
        assert outer_comps[m]['all_five_improved_vs_R45'] is True
        assert outer_comps[m]['all_five_improved_vs_R78'] is True
        assert outer_comps[m]['mean_reduction_pct_vs_R45'] >= 1.57
        assert all5_comps[m]['all_five_improved_vs_R45'] is True
        assert all5_comps[m]['all_five_improved_vs_R78'] is True
        assert all5_comps[m]['mean_reduction_pct_vs_R45'] >= 2.10

    # Verify 8-phase weights form a strict nonnegative partition of unity:
    full_df = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    ts_1439 = full_df.iloc[1439:1439 + H, 0]
    ws = eight_phase_weights(ts_1439)
    assert len(ws) == 8
    for w in ws:
        assert (w >= 0).all()
    np.testing.assert_allclose(sum(ws), 1.0, rtol=0, atol=1e-12)

    # Verify strict causal invariance at origin=1439 when y[1439:] is corrupted:
    y_full = full_df.iloc[:, 1:].to_numpy(float)
    y_mut = y_full.copy()
    y_mut[1439:] = 9.99e11

    sha_1439 = sha(R48 / 'prefix_1439.csv')
    ref = np.load(R48 / 'predictions/1439/R45_style_causal_rebuild.npy')
    r78 = np.load(R78 / 'predictions/1439/c30_diurnal_grand_pareto.npy')
    r56 = np.load(R56 / 'predictions/1439/fourier_r54_bridge.npy')
    r60 = np.load(R60 / 'predictions/1439/gpu_gated_pareto.npy')
    r61 = np.load(R61 / 'predictions/1439/cal_gpu_pareto_25.npy')
    r64_br = np.load(R64 / 'predictions/1439/toto2_r56_bridge.npy')
    r65_g61 = np.load(R65 / 'predictions/1439/grand_pareto_br_g61.npy')

    emp_c = empirical_cell30_pair(y_full, 1439)
    emp_m = empirical_cell30_pair(y_mut, 1439)
    for k in emp_c:
        assert np.array_equal(emp_c[k], emp_m[k])

    out_c = build_r81_for_origin(y_full, 1439, sha_1439, ts_1439, r78, ref, r56, r60, r61, r64_br, r65_g61, emp_c)
    out_m = build_r81_for_origin(y_mut, 1439, sha_1439, ts_1439, r78, ref, r56, r60, r61, r64_br, r65_g61, emp_m)
    for k in out_c:
        assert np.array_equal(out_c[k], out_m[k]), f'Causal leak detected in {k}'

    # Submission integrity check:
    test_template = pd.read_csv(ROOT / 'data/cell30/cell_30_test.csv')
    for item in ev['exports']:
        df_sub = pd.read_csv(item['path'])
        assert df_sub.shape == (289, 31)
        assert list(df_sub.columns) == list(test_template.columns)
        assert df_sub.iloc[:, 0].equals(test_template.iloc[:, 0])
        vals = df_sub.iloc[:, 1:].to_numpy(float)
        assert np.isfinite(vals).all() and (vals >= 1.0).all()
        assert item['q90_flow'] >= 2.25e6
    print('ALL R81 CELL30 EIGHT-PHASE CAUSALITY AND SUBMISSION CHECKS PASSED')


if __name__ == '__main__':
    test_r81_cell30_causality_and_exports()
