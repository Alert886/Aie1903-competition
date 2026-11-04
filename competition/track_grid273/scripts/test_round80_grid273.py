"""Causal isolation, 8-phase partition of unity, and submission verification tests for Round 80 Grid 273."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read
from round66_grid273_evaluate import OUT as G66, H
from round79_grid273_harmonic_5phase import build_r79_harmonic_5phase
from round80_grid273_eight_phase import OUT, eight_phase_weights, build_r80_eight_phase


def test_r80_causality_and_exports():
    plan = read(OUT / 'plan.json')
    ev = read(OUT / 'evaluation.json')
    assert plan['no_current_or_future_labels'] is True
    assert ev['sunday_uploaded_to_server'] is False
    assert ev['six_fold_r80_vs_r79']['all_five_improved_vs_r79'] is True
    assert ev['six_fold_r80_vs_r79']['mean_reduction_pct_vs_r79'] >= 1.0

    comps = {c['model']: c for c in ev['r80_1439_comparisons']}
    for m in ('r80_eight_phase_grand_pareto', 'r80_eight_phase_ultra_mae_rmse', 'r80_eight_phase_ultra_relative'):
        assert comps[m]['all_five_improved_vs_R79'] is True
        assert comps[m]['mean_reduction_pct_vs_R79'] >= 1.05
        assert comps[m]['mean_reduction_pct_vs_R77'] >= 5.90
        assert comps[m]['mean_reduction_pct_vs_R70'] >= 16.10

    # Verify 8-phase weights form a strict nonnegative partition of unity:
    full_df = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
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

    with np.load(G66 / 'r78_grid273_fast_cache.npz') as f:
        r77_1439 = f['r77_1439']
    with np.load(G66 / 'r75_dev_cache.npz') as f:
        qc = f['fwd_qc_1439']
        ps_c = f['fwd_ps_1439']
        p4_c = f['fwd_p4_1439']
        p5_c = f['fwd_p5_1439']

    r79_c = build_r79_harmonic_5phase(y_full, 1439, ts_1439, r77_1439, qc, ps_c, p4_c, p5_c)['r79_harmonic_5phase_q90_protected']
    r79_m = build_r79_harmonic_5phase(y_mut, 1439, ts_1439, r77_1439, qc, ps_c, p4_c, p5_c)['r79_harmonic_5phase_q90_protected']
    assert np.array_equal(r79_c, r79_m)

    out_c = build_r80_eight_phase(y_full, 1439, ts_1439, r77_1439, r79_c, qc, ps_c, p4_c, p5_c)
    out_m = build_r80_eight_phase(y_mut, 1439, ts_1439, r77_1439, r79_m, qc, ps_c, p4_c, p5_c)
    for k in out_c:
        assert np.array_equal(out_c[k], out_m[k]), f'Causal leak detected in {k}'

    # Submission integrity check:
    test_template = pd.read_csv(ROOT / 'data/grid273/grid_test.csv')
    for item in ev['exports']:
        df_sub = pd.read_csv(item['path'])
        assert df_sub.shape == (289, 274)
        assert list(df_sub.columns) == list(test_template.columns)
        assert df_sub.iloc[:, 0].equals(test_template.iloc[:, 0])
        vals = df_sub.iloc[:, 1:].to_numpy(float)
        assert np.isfinite(vals).all() and (vals >= 1.0).all()
        assert item['q90_flow'] >= 9.85e5
    print('ALL R80 EIGHT-PHASE CAUSALITY AND SUBMISSION CHECKS PASSED')


if __name__ == '__main__':
    test_r80_causality_and_exports()
