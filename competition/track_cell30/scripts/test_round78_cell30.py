"""Causal isolation, diurnal partition, and submission verification tests for Round 78 Cell 30."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read
from round48_plan import H, OUT as R48
from round54_ultra_high_gate_bayes import OUT as R54
from round56_fourier_regime_hybrid import OUT as R56
from round64_toto2_t0beta_families import OUT as R64
from round65_seven_family_grand_pareto import OUT as R65
from round78_cell30_diurnal_four_zone import (
    OUT,
    CELLS,
    diurnal_weights,
    empirical_cell30_pair,
    make_cell30_features,
    build_r78_candidates_for_origin,
)


def test_r78_causality_and_exports():
    plan = read(OUT / 'plan.json')
    ev = read(OUT / 'evaluation.json')
    assert plan['no_current_or_future_labels'] is True

    outer_comps = {c['model']: c for c in ev['outer_3window_comparisons']}
    all5_comps = {c['model']: c for c in ev['all_5window_comparisons']}
    for m in ('c30_diurnal_grand_pareto', 'c30_diurnal_strong_relative', 'c30_diurnal_peak_mae_rmse'):
        assert outer_comps[m]['all_five_improved'] is True
        assert all5_comps[m]['all_five_improved'] is True
        assert outer_comps[m]['mean_reduction_pct_vs_R45'] >= 1.20
        assert all5_comps[m]['mean_reduction_pct_vs_R45'] >= 1.64

    # Verify diurnal weights form a nonnegative partition of unity:
    tr_df = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    ts_1439 = tr_df.iloc[1439:1439 + H, 0]
    wn, wm, wmid, we = diurnal_weights(ts_1439)
    assert (wn >= 0).all() and (wm >= 0).all() and (wmid >= 0).all() and (we >= 0).all()
    np.testing.assert_allclose(wn + wm + wmid + we, 1.0, rtol=0, atol=1e-12)

    # Causal invariance test at origin=1439:
    y_full = tr_df.iloc[:, 1:].to_numpy(float)
    y_mut = y_full.copy()
    y_mut[1439:] = 9.99e11

    emp_c = empirical_cell30_pair(y_full, 1439)
    emp_m = empirical_cell30_pair(y_mut, 1439)
    for k in emp_c:
        assert np.array_equal(emp_c[k], emp_m[k])

    sha_1439 = read(R48 / 'plan.json')['origins'][4]['sha256']
    ref = np.load(R48 / 'predictions/1439/R45_style_causal_rebuild.npy')
    r54 = np.load(R54 / 'predictions/1439/ultra_high_35.npy')
    r56 = np.load(R56 / 'predictions/1439/fourier_r54_bridge.npy')
    r64_br = np.load(R64 / 'predictions/1439/toto2_r56_bridge.npy')
    r64_g61 = np.load(R64 / 'predictions/1439/toto2_gated_r61.npy')
    r65_br = np.load(R65 / 'predictions/1439/grand_pareto_br_g60.npy')
    r65_tb = np.load(R65 / 'predictions/1439/grand_pareto_tail_boost.npy')

    f_c, qc_c, pl_c, p3_c, p1_c = make_cell30_features(y_full[:1439], 1439, sha_1439, r54, r64_br, r64_g61, r65_tb, emp_c)
    f_m, qc_m, pl_m, p3_m, p1_m = make_cell30_features(y_mut[:1439], 1439, sha_1439, r54, r64_br, r64_g61, r65_tb, emp_m)
    assert np.array_equal(f_c, f_m)

    out_c = build_r78_candidates_for_origin(ts_1439, ref, r54, r56, r64_br, r64_g61, r65_br, r65_tb, emp_c, qc_c, pl_c, p3_c, p1_c, np.zeros((H, CELLS)))
    out_m = build_r78_candidates_for_origin(ts_1439, ref, r54, r56, r64_br, r64_g61, r65_br, r65_tb, emp_m, qc_m, pl_m, p3_m, p1_m, np.zeros((H, CELLS)))
    for k in out_c:
        assert np.array_equal(out_c[k], out_m[k])

    # Submission integrity check:
    test_template = pd.read_csv(ROOT / 'data/cell30/cell_30_test.csv')
    for item in ev['exports']:
        df_sub = pd.read_csv(item['path'])
        assert df_sub.shape == (289, 31)
        assert list(df_sub.columns) == list(test_template.columns)
        assert df_sub.iloc[:, 0].equals(test_template.iloc[:, 0])
        vals = df_sub.iloc[:, 1:].to_numpy(float)
        assert np.isfinite(vals).all() and (vals >= 1.0).all()
    print('ALL R78 CELL30 CAUSALITY AND SUBMISSION CHECKS PASSED')


if __name__ == '__main__':
    test_r78_causality_and_exports()
