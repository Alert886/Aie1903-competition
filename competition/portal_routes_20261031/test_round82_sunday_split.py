"""Isolation and submission verification tests for Round 82 Stratified 8h Sunday Dev / 16h Sunday-Upweighted Training."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, read
from round66_grid273_evaluate import OUT as G66
from round82_sunday_8h_dev_16h_upweighted import OUT, get_sunday_split_masks, build_grid273_r82_for_origin


def test_r82_split_isolation_and_exports():
    plan = read(OUT / 'plan.json')
    ev = read(OUT / 'evaluation.json')
    assert plan['no_dev_leakage'] is True
    assert ev['automatic_submission'] is False
    assert ev['grid273_1439_r82_vs_r80']['all_five_improved_vs_r80'] is True

    for row in ev['grid273_8h_sunday_dev'][2:]:
        assert row['all_five_improved'] is True
        assert row['mean_red_vs_wk_r75_pct'] >= 6.0
    for row in ev['cell30_8h_sunday_dev'][1:]:
        assert row['all_five_improved'] is True
        assert row['mean_red_vs_wk_pct'] >= 7.1

    df_grid = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
    sun_idx, sun_ts, dev_mask_288, train_sun_mask_288 = get_sunday_split_masks(df_grid.iloc[:, 0])
    assert int(dev_mask_288.sum()) == 96
    assert int(train_sun_mask_288.sum()) == 192
    assert not (dev_mask_288 & train_sun_mask_288).any()

    # Verify strict invariance when the 8 held-out Sunday dev hours (96 rows) are corrupted:
    train_sun_global_idx = sun_idx[train_sun_mask_288]
    dev_sun_global_idx = sun_idx[dev_mask_288]
    y_grid = df_grid.iloc[:, 1:].to_numpy(float)
    y_mut = y_grid.copy()
    y_mut[dev_sun_global_idx] = 9.99e11

    with np.load(G66 / 'r78_grid273_fast_cache.npz') as f:
        r77_1439 = f['r77_1439']
    with np.load(G66 / 'r75_dev_cache.npz') as f:
        qc = f['fwd_qc_1439']
        ps = f['fwd_ps_1439']
        p4 = f['fwd_p4_1439']
        p5 = f['fwd_p5_1439']
    ts_1439 = df_grid.iloc[1439:1439 + 289, 0]

    _, p_clean = build_grid273_r82_for_origin(y_grid, 1439, ts_1439, r77_1439, qc, ps, p4, p5, train_sun_global_idx, dev_sun_global_idx, w_sun=4.0)
    _, p_mut = build_grid273_r82_for_origin(y_mut, 1439, ts_1439, r77_1439, qc, ps, p4, p5, train_sun_global_idx, dev_sun_global_idx, w_sun=4.0)
    assert np.array_equal(p_clean, p_mut), '8h Sunday Dev leakage detected!'

    test_grid = pd.read_csv(ROOT / 'data/grid273/grid_test.csv')
    for item in ev['exports']:
        df_sub = pd.read_csv(item['path'])
        assert df_sub.shape == (289, 274)
        assert list(df_sub.columns) == list(test_grid.columns)
        vals = df_sub.iloc[:, 1:].to_numpy(float)
        assert np.isfinite(vals).all() and (vals >= 1.0).all()
        assert item['q90_flow'] >= 9.85e5
    print('ALL R82 SUNDAY 8H-DEV / 16H-UPWEIGHTED ISOLATION AND SUBMISSION CHECKS PASSED')


if __name__ == '__main__':
    test_r82_split_isolation_and_exports()
