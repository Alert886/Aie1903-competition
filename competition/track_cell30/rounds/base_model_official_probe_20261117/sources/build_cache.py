import os, json, time
import numpy as np
import pandas as pd
import torch

ORIGINS = (336, 625, 861, 1150, 1439, 1728)
H, C = 289, 30

L9  = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)
L21 = np.array([.01, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5,
                .55, .6, .65, .7, .75, .8, .85, .9, .95, .99], dtype=np.float64)
L33 = np.array([.005, .01, .02, .035, .05, .075, .10, .125, .15, .20, .25,
                .30, .35, .40, .45, .50, .55, .60, .65, .70, .75,
                .80, .85, .875, .90, .925, .95, .965, .98, .99, .995, .998, .999], dtype=np.float64)

def interp_to_33(q, levels_in):
    # q: (K, H, C) -> (33, H, C) using log-space linear extrapolation in tails
    q_pos = np.maximum(q, 50.0)
    lq = np.log(q_pos)
    K = len(levels_in)
    out = np.empty((len(L33), H, C), dtype=np.float64)
    # Tail slopes in normal-quantile / logit space
    from scipy.special import ndtri
    z_in = ndtri(levels_in)
    z_out = ndtri(L33)
    for idx, zo in enumerate(z_out):
        if zo <= z_in[0]:
            slope = np.maximum((lq[1] - lq[0]) / (z_in[1] - z_in[0]), 0.0)
            out[idx] = lq[0] + slope * (zo - z_in[0])
        elif zo >= z_in[-1]:
            slope = np.maximum((lq[-1] - lq[-2]) / (z_in[-1] - z_in[-2]), 0.0)
            # Damp extreme upper tail slightly to prevent explosive log-extrapolation
            out[idx] = lq[-1] + 0.75 * slope * (zo - z_in[-1])
        else:
            j = np.searchsorted(z_in, zo) - 1
            w = (zo - z_in[j]) / (z_in[j+1] - z_in[j])
            out[idx] = (1.0 - w) * lq[j] + w * lq[j+1]
    res = np.exp(out)
    return np.maximum.accumulate(res, axis=0)

y_df = pd.read_csv('/ai/aie1903/work/r83_reconstruction_v1/competition/round48_cell30_causal_state_20261104/prefix_1728.csv')
y = y_df.iloc[:, 1:].to_numpy(np.float64)
ts = pd.to_datetime(y_df['timestamp'])

point_specs = {
    'sub_log_j300_med': '/ai/aie1903/work/cell30_substantial_training_20261106_v1/predictions/{o}/log_joint300_median_delta.npy',
    'sub_raw_r100_med': '/ai/aie1903/work/cell30_substantial_training_20261106_v1/predictions/{o}/raw_risk100_median_delta.npy',
    'sub_raw_r300_med': '/ai/aie1903/work/cell30_substantial_training_20261106_v1/predictions/{o}/raw_risk300_median_delta.npy',
    'sub_log_j300_mean':'/ai/aie1903/work/cell30_substantial_training_20261106_v1/predictions/{o}/log_joint300_mean_delta.npy',
    'event_mean':       '/ai/aie1903/work/cell30_substantial_training_20261106_v1/event_mixture_v1/predictions/{o}/event_mean.npy',
    'event_median':     '/ai/aie1903/work/cell30_substantial_training_20261106_v1/event_mixture_v1/predictions/{o}/event_median.npy',
    'hb_ridge12':       '/ai/aie1903/work/cell30_horizon_bridge_20261106_v2/predictions/{o}/ridge_tau12.npy',
    'hb_var12':         '/ai/aie1903/work/cell30_horizon_bridge_20261106_v2/predictions/{o}/var_tau12.npy',
    'lrn_bal08':        '/ai/aie1903/work/cell30_learned_fusion_v1/predictions/{o}/full_balanced08.npy',
    'lrn_rmse08':       '/ai/aie1903/work/cell30_learned_fusion_v1/predictions/{o}/full_rmse08.npy',
    'tf_shared':        '/ai/aie1903/work/cell30_temporal_fusion_20261106_v1/predictions/{o}/full_shared_mean.npy',
    'cc_total':         '/ai/aie1903/work/cell30_cross_cell_chronos_20261106_v1/predictions/{o}/joint_with_total_learned_delta_frozen25.npy',
    'jp_replace':       '/ai/aie1903/work/cell30_joint_peak_training_20261106_v1/fusion_predictions/{o}/joint100_replace_median.npy',
    'ds_mse12':         '/ai/aie1903/work/cell30_direct_short_20261106_v1/predictions/{o}/mse_anchor_global_tau12.npy',
    'pk_up04':          '/ai/aie1903/work/cell30_peak_residual_v1/predictions/{o}/upward_cap04.npy',
}

quant_specs = {
    'q_sub_log_joint': '/ai/aie1903/work/cell30_substantial_release_20261106/origins/{o}/log_joint_quantiles.npy',
    'q_sub_raw_long':  '/ai/aie1903/work/cell30_substantial_release_20261106/origins/{o}/raw_long_quantiles.npy',
    'q_sub_raw_risk':  '/ai/aie1903/work/cell30_substantial_release_20261106/origins/{o}/raw_risk_quantiles.npy',
    'q_sub_abs_risk':  '/ai/aie1903/work/cell30_substantial_release_20261106/origins/{o}/raw_risk_absolute_quantiles.npy',
    'q_jp_native32':   '/ai/aie1903/work/cell30_joint_peak_training_20261106_v1/controls/{o}/frozen_native32/quantiles.npy',
    'q_t0beta_raw':    '/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition/round64_cell30_toto2_t0beta_families_20261104/gpu/foundation/t0beta/raw/{o}/quantiles.npy',
    'q_t0beta_log':    '/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition/round64_cell30_toto2_t0beta_families_20261104/gpu/foundation/t0beta/log/{o}/quantiles.npy',
    'q_t0beta_asinh':  '/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition/round64_cell30_toto2_t0beta_families_20261104/gpu/foundation/t0beta/asinh/{o}/quantiles.npy',
    'q_t0gamma_raw':   '/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition/round48_cell30_causal_state_20261104/gpu/foundation/t0gamma/raw/{o}/quantiles.npy',
    'q_t0gamma_log':   '/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition/round48_cell30_causal_state_20261104/gpu/foundation/t0gamma/log/{o}/quantiles.npy',
    'q_timestral_raw': '/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition/round48_cell30_causal_state_20261104/gpu/foundation/timestral/raw/{o}/quantiles.npy',
    'q_timestral_log': '/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition/round48_cell30_causal_state_20261104/gpu/foundation/timestral/log/{o}/quantiles.npy',
    'q_cc_total':      '/ai/aie1903/work/cell30_cross_cell_chronos_20261106_v1/quantiles/{o}/joint_with_total/frozen/quantiles.npy',
    'q_timesfm_raw':   '/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition/round48_cell30_causal_state_20261104/gpu/foundation/timesfm/raw/{o}/quantiles.npy',
    'q_timesfm_sdiff': '/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition/round60_cell30_gpu_representations_20261104/gpu/foundation/timesfm/seasonaldiff/{o}/quantiles.npy',
    'q_toto1b_logj':   '/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition/round64_cell30_toto2_t0beta_families_20261104/gpu/foundation/toto1b/log_joint/{o}/quantiles.npy',
}

t0 = time.time()
p_names = list(point_specs.keys())
q_names = list(quant_specs.keys())

points = {}
quants33 = {}
for o in ORIGINS:
    p_stack = []
    for k in p_names:
        arr = np.load(point_specs[k].format(o=o)).astype(np.float64)
        assert arr.shape == (H, C) and np.isfinite(arr).all()
        p_stack.append(np.maximum(arr, 50.0))
    points[o] = np.stack(p_stack, axis=0)  # (M_p, H, C)

    q_stack = []
    for k in q_names:
        arr = np.load(quant_specs[k].format(o=o)).astype(np.float64)
        assert arr.shape[1:] == (H, C) and np.isfinite(arr).all()
        arr = np.maximum.accumulate(np.maximum(arr, 50.0), axis=0)
        q33 = interp_to_33(arr, L21 if arr.shape[0] == 21 else L9)
        q_stack.append(q33)
    quants33[o] = np.stack(q_stack, axis=0)  # (M_q, 33, H, C)

np.savez_compressed(
    '/root/cell30_opt_20261114/bank_cache.npz',
    y=y,
    L33=L33,
    p_names=np.array(p_names),
    q_names=np.array(q_names),
    **{f'p_{o}': points[o] for o in ORIGINS},
    **{f'q_{o}': quants33[o] for o in ORIGINS},
)
print(f"Saved bank_cache.npz in {time.time()-t0:.2f}s | points={len(p_names)}, quants={len(q_names)}")
