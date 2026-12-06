"""Causal isolation and submission verification tests for Round 75 Grid 273."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read
from round66_grid273_evaluate import OUT as G66, H, CELLS
from round74_grid273_relative_risk import make_grid_features, crossfit_tree_delta
from round75_grid273_bayes_consensus import OUT, build_r75_for_origin


def test_r75_causality_and_exports():
    plan = read(OUT / 'plan.json')
    ev = read(OUT / 'evaluation.json')
    assert plan['no_current_or_future_labels'] is True
    assert ev['sunday_uploaded_to_server'] is False

    sun_comps = {c['model']: c for c in ev['sunday_comparisons']}
    for m in ('r75_grand_pareto_balanced', 'r75_strong_relative_risk'):
        assert sun_comps[m]['all_five_improved'] is True
        assert sun_comps[m]['last_three_each_ge_3pct'] is True
        assert sun_comps[m]['mean_reduction_pct_vs_R70'] >= 3.85

    pool_comps = {c['model']: c for c in ev['forward_outer_pooled_comparisons']}
    assert pool_comps['r75_dual_all5_protected']['all_five_improved'] is True
    assert sun_comps['r75_dual_all5_protected']['all_five_improved'] is True
    assert sun_comps['r75_dual_all5_protected']['mean_reduction_pct_vs_R70'] >= 3.25
    assert pool_comps['r75_dual_all5_protected']['mean_reduction_pct_vs_R70'] >= 2.75

    # Causal invariance test at origin=1439:
    full_df = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
    y_full = full_df.iloc[:, 1:].to_numpy(float)
    y_mut = y_full.copy()
    y_mut[1439:] = 9.99e11

    p_r70 = np.load(G66 / 'predictions/fwd/1439/grand_pareto_5m.npy')
    f_clean, qc_c, ps_c, p4_c, p5_c = make_grid_features('fwd', y_full[:1439], 1439, p_r70)
    f_mut, qc_m, ps_m, p4_m, p5_m = make_grid_features('fwd', y_mut[:1439], 1439, p_r70)
    assert np.array_equal(f_clean, f_mut)

    with np.load(G66 / 'empirical_fwd_cache.npz') as f:
        emp_1439 = {'mape': f['1439_mape'], 'm1e4': f['1439_masked1e4'], 'm1e5': f['1439_masked1e5']}
    with np.load(G66 / 'r75_dev_cache.npz') as f:
        delta_1439 = f['delta_1439']

    out_clean = build_r75_for_origin('fwd', y_full[:1439], 1439, p_r70, emp_1439, qc_c, ps_c, p4_c, p5_c, delta_1439)
    out_mut = build_r75_for_origin('fwd', y_mut[:1439], 1439, p_r70, emp_1439, qc_m, ps_m, p4_m, p5_m, delta_1439)
    for k in out_clean:
        assert np.array_equal(out_clean[k], out_mut[k]), f'Causal leak detected in {k}'

    # Submission integrity check:
    test_template = pd.read_csv(ROOT / 'data/grid273/grid_test.csv')
    for item in ev['exports']:
        df_sub = pd.read_csv(item['path'])
        assert df_sub.shape == (289, 274)
        assert list(df_sub.columns) == list(test_template.columns)
        assert df_sub.iloc[:, 0].equals(test_template.iloc[:, 0])
        vals = df_sub.iloc[:, 1:].to_numpy(float)
        assert np.isfinite(vals).all() and (vals >= 1.0).all()
    print('ALL R75 CAUSALITY AND SUBMISSION CHECKS PASSED')


if __name__ == '__main__':
    test_r75_causality_and_exports()
