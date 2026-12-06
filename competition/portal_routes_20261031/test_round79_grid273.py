"""Causal isolation, cell-harmonic hazard invariance, and submission verification tests for Round 79 Grid 273."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read
from round66_grid273_evaluate import OUT as G66, H, CELLS
from round79_grid273_harmonic_5phase import OUT, build_r79_harmonic_5phase


def test_r79_causality_and_exports():
    plan = read(OUT / 'plan.json')
    ev = read(OUT / 'evaluation.json')
    assert plan['no_current_or_future_labels'] is True
    assert ev['sunday_uploaded_to_server'] is False
    assert ev['six_fold_r79_vs_r77']['all_five_improved'] is True

    comps = {c['model']: c for c in ev['r79_1439_comparisons']}
    for m in ('r79_harmonic_5phase_q90_protected', 'r79_harmonic_5phase_grand', 'r79_harmonic_5phase_strong_mape'):
        assert comps[m]['all_five_improved_vs_R77'] is True
        assert comps[m]['mean_reduction_pct_vs_R77'] >= 5.0
        assert comps[m]['mean_reduction_pct_vs_R70'] >= 15.6

    # Verify strict causal invariance at origin=1439 when y[1439:] is corrupted:
    full_df = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
    ts_1439 = full_df.iloc[1439:1439 + H, 0]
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

    out_c = build_r79_harmonic_5phase(y_full, 1439, ts_1439, r77_1439, qc, ps_c, p4_c, p5_c)
    out_m = build_r79_harmonic_5phase(y_mut, 1439, ts_1439, r77_1439, qc, ps_c, p4_c, p5_c)
    for k in out_c:
        assert np.array_equal(out_c[k], out_m[k]), f'Causal leak detected in {k}'

    # Submission integrity check:
    test_template = pd.read_csv(ROOT / 'data/grid273/grid_test.csv')
    exports = {item['file']: item for item in ev['exports']}
    assert exports['grid273_R79_HARMONIC_5PHASE_Q90_PROTECTED.csv']['q90_flow'] >= 9.85e5
    for item in ev['exports']:
        df_sub = pd.read_csv(item['path'])
        assert df_sub.shape == (289, 274)
        assert list(df_sub.columns) == list(test_template.columns)
        assert df_sub.iloc[:, 0].equals(test_template.iloc[:, 0])
        vals = df_sub.iloc[:, 1:].to_numpy(float)
        assert np.isfinite(vals).all() and (vals >= 1.0).all()
    print('ALL R79 HARMONIC 5-PHASE CAUSALITY AND SUBMISSION CHECKS PASSED')


if __name__ == '__main__':
    test_r79_causality_and_exports()
