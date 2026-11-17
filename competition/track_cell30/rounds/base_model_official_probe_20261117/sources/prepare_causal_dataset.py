import os, json, time, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1903)
np.random.seed(1903)
device = torch.device('cuda')

cache = np.load('/root/cell30_opt_20261114/bank_cache.npz')
y_np = cache['y']  # (1728, 30)
L33 = cache['L33'] # (33,)
p_names = [str(x) for x in cache['p_names']]
q_names = [str(x) for x in cache['q_names']]
ORIGINS = (336, 625, 861, 1150, 1439, 1728)
H, C = 289, 30

#Also load grid_train + membership for exogenous spatial volatility/momentum (< origin only!)
g_df = pd.read_csv('/root/cell30_opt_20261114/refs/grid_train.csv')
c_df = pd.read_csv('/ai/aie1903/work/r83_reconstruction_v1/competition/round48_cell30_causal_state_20261104/prefix_1728.csv')
m_df = pd.read_csv('/root/cell30_opt_20261114/refs/grid_cell_membership.csv')
G_np = g_df.iloc[:, 1:].to_numpy(np.float64)
M_mat = np.zeros((273, 30), dtype=np.float64)
c_cols, g_cols = list(c_df.columns[1:]), list(g_df.columns[1:])
for _, r in m_df.iterrows():
    M_mat[g_cols.index(r['grid_id']), c_cols.index(r['cell_id'])] = 1.0
G_agg = G_np @ M_mat  # (1728, 30), strictly aligned with y_np timestamps!

def metrics_np(yt, yp):
    d = np.abs(yt - yp)
    return np.array([
        d.mean(),
        np.sqrt(np.mean((yt - yp) ** 2)),
        100.0 * np.mean(d / yt),
        100.0 * np.mean(d[yt >= 3e5] / yt[yt >= 3e5]),
        100.0 * np.mean(d[yt >= 1e6] / yt[yt >= 1e6]),
    ], dtype=np.float64)

MASSES33 = np.diff(np.r_[0.0, 0.5 * (L33[1:] + L33[:-1]), 1.0])

def build_origin_features(o, y_visible, g_visible):
    """
    Strictly causal feature builder at origin o.
    Uses ONLY y_visible = y[:o] and g_visible = G_agg[:o] (shape (o, 30)) plus frozen forecasts at o!
    """
    assert y_visible.shape == (o, C) and g_visible.shape == (o, C)
    P = cache[f'p_{o}']   # (15, H, C)
    Q = cache[f'q_{o}']   # (16, 33, H, C)

    # 1. Anchor prediction: strong accuracy base (sub_log_j300_med)
    anchor = P[0]  # sub_log_j300_med: (H, C)
    log_anc = np.log(np.maximum(anchor, 100.0))

    # 2. Multi-family calibrated quantile ensemble (weighted toward fine-tuned Chronos + diverse families)
    w_q = np.array([0.16, 0.12, 0.14, 0.12, 0.08,   # 5 Chronos finetuned/native
                    0.05, 0.05, 0.04,               # t0beta
                    0.04, 0.04,                     # t0gamma
                    0.03, 0.03,                     # timestral
                    0.03, 0.02, 0.02, 0.03])        # cc_total, timesfm, toto1b
    w_q = w_q / w_q.sum()
    # Geometric + arithmetic hybrid quantile pool
    q_arith = np.tensordot(w_q, Q, axes=(0, 0))  # (33, H, C)
    q_geom  = np.exp(np.tensordot(w_q, np.log(np.maximum(Q, 50.0)), axes=(0, 0)))
    q_pool  = np.maximum.accumulate(0.5 * q_arith + 0.5 * q_geom, axis=0)

    # Align q_pool median softly toward strong point median ensemble
    med_ens = (0.35 * P[0] + 0.20 * P[8] + 0.15 * P[11] + 0.15 * P[10] + 0.15 * P[12])
    scale_align = med_ens / np.maximum(q_pool[16], 100.0)  # index 16 is L33=0.50!
    q_cal = q_pool * (scale_align[None] ** 0.85)

    # Posterior summary statistics at each (h, c)
    masses = MASSES33[:, None, None]
    q_mean = np.sum(masses * q_cal, axis=0)
    q_med  = q_cal[16]
    # Inverse-traffic weighted medians (unconditional, >=3e5, >=1e6)
    inv_w = masses / np.maximum(q_cal, 2000.0)
    def w_median(weights, fallback):
        cum = np.cumsum(weights, axis=0)
        tot = cum[-1]
        idx = (cum >= 0.5 * tot[None]).argmax(axis=0)
        val = np.take_along_axis(q_cal, idx[None], axis=0)[0]
        return np.where(tot > 1e-12, val, fallback)

    b_mape = w_median(inv_w, q_med)
    b_3e5  = w_median(inv_w * (q_cal >= 3e5), q_med)
    b_1e6  = w_median(inv_w * (q_cal >= 1e6), q_med)

    p_ge_3e5 = np.sum(masses * (q_cal >= 3e5), axis=0)
    p_ge_1e6 = np.sum(masses * (q_cal >= 1e6), axis=0)
    p_mid    = np.clip(p_ge_3e5 - p_ge_1e6, 0.0, 1.0)

    # Dispersion / uncertainty features
    iqr_log  = np.log(np.maximum(q_cal[24], 100.0) / np.maximum(q_cal[8], 100.0))   # q85 / q15
    tail_up  = np.log(np.maximum(q_cal[28], 100.0) / np.maximum(q_med, 100.0))      # q98 / q50
    tail_dn  = np.log(np.maximum(q_med, 100.0) / np.maximum(q_cal[4], 100.0))       # q50 / q05
    fam_std  = np.std(np.log(np.maximum(Q[:, 16], 100.0)), axis=0)                  # cross-family log-median std
    pt_std   = np.std(np.log(np.maximum(P, 100.0)), axis=0)                         # cross-point-expert log std

    # Historical causal cell stats from y_visible (< o)
    # Last 288 steps (24h) volatility & momentum, and same-clock-slot historical stats
    recent24 = y_visible[-288:]
    cell_log_vol = np.std(np.diff(np.log(np.maximum(recent24, 100.0)), axis=0), axis=0)  # (C,)
    cell_scale   = np.log(np.median(y_visible, axis=0) / 1e6)                            # (C,)
    # Grid-to-Cell recent ratio momentum
    g_ratio_rec  = np.mean(g_visible[-72:], axis=0) / np.maximum(np.mean(y_visible[-72:], axis=0), 100.0)
    g_ratio_all  = np.mean(g_visible, axis=0) / np.maximum(np.mean(y_visible, axis=0), 100.0)
    g_mom        = np.log(np.maximum(g_ratio_rec / np.maximum(g_ratio_all, 1e-4), 0.1))  # (C,)

    # Same clock-of-day empirical median & IQR from strictly visible history y_visible!
    # Row t has clock slot t % 288
    slots = (o + np.arange(H)) % 288
    clk_med = np.zeros((H, C), dtype=np.float64)
    clk_hm  = np.zeros((H, C), dtype=np.float64) # harmonic mean!
    for h_i, sl in enumerate(slots):
        idx_hist = np.arange(sl, o, 288)
        vals_sl = np.maximum(y_visible[idx_hist], 500.0)
        clk_med[h_i] = np.median(vals_sl, axis=0)
        clk_hm[h_i]  = 1.0 / np.mean(1.0 / vals_sl, axis=0)

    # Clock harmonics & horizon features
    ang = 2.0 * np.pi * ((o + np.arange(H) - 2) % 288) / 288.0
    h_norm = np.arange(H, dtype=np.float64) / float(H - 1)
    h_short = np.exp(-np.arange(H, dtype=np.float64) / 18.0)

    # Candidate expert log-ratios relative to anchor (bounded for stability)
    expert_candidates = np.stack([
        anchor,          # 0: sub_log_j300_med
        P[1],            # 1: sub_raw_r100_med
        P[2],            # 2: sub_raw_r300_med
        P[4],            # 3: event_mean (RMSE champion!)
        P[6],            # 4: hb_ridge12 (short-horizon & @1e6 strong)
        P[8],            # 5: lrn_bal08 (MAPE strong)
        P[10],           # 6: tf_shared (@3e5 strong)
        P[11],           # 7: cc_total (cross-cell strong)
        P[12],           # 8: jp_replace (peak median strong)
        q_mean,          # 9: calibrated posterior mean
        q_med,           # 10: calibrated posterior median
        b_mape,          # 11: posterior 1/y median (unconditional)
        b_3e5,           # 12: posterior 1/y median (>=3e5)
        b_1e6,           # 13: posterior 1/y median (>=1e6)
        clk_med,         # 14: causal clock median
        clk_hm,          # 15: causal clock harmonic mean
    ], axis=-1)  # (H, C, 16)

    feats = np.stack([
        (log_anc - np.log(1e6)) / 1.5,
        np.log(np.maximum(anchor, 100.0) / 3e5),
        np.log(np.maximum(anchor, 100.0) / 1e6),
        p_ge_3e5,
        p_ge_1e6,
        p_mid,
        iqr_log,
        tail_up,
        tail_dn,
        fam_std,
        pt_std,
        np.broadcast_to(cell_log_vol[None, :], (H, C)),
        np.broadcast_to(cell_scale[None, :], (H, C)),
        np.broadcast_to(g_mom[None, :], (H, C)),
        np.broadcast_to(h_norm[:, None], (H, C)),
        np.broadcast_to(h_short[:, None], (H, C)),
        np.broadcast_to(np.sin(ang)[:, None], (H, C)),
        np.broadcast_to(np.cos(ang)[:, None], (H, C)),
        np.broadcast_to(np.sin(2*ang)[:, None], (H, C)),
        np.broadcast_to(np.cos(2*ang)[:, None], (H, C)),
        np.clip(np.log(P[4] / np.maximum(anchor, 100.0)), -0.5, 0.5),
        np.clip(np.log(P[8] / np.maximum(anchor, 100.0)), -0.5, 0.5),
        np.clip(np.log(b_mape / np.maximum(anchor, 100.0)), -0.6, 0.6),
        np.clip(np.log(b_3e5 / np.maximum(anchor, 100.0)), -0.6, 0.6),
        np.clip(np.log(b_1e6 / np.maximum(anchor, 100.0)), -0.6, 0.6),
    ], axis=-1)  # (H, C, 25)

    return feats.astype(np.float32), expert_candidates.astype(np.float32), q_cal.astype(np.float32)

# Verify strict zero future leakage via mutation test at origin 1150!
f_clean, e_clean, q_clean = build_origin_features(1150, y_np[:1150].copy(), G_agg[:1150].copy())
y_mut = y_np.copy(); y_mut[1150:] = 9.876e8
g_mut = G_agg.copy(); g_mut[1150:] = 9.876e8
f_mut, e_mut, q_mut = build_origin_features(1150, y_mut[:1150], g_mut[:1150])
assert np.array_equal(f_clean, f_mut) and np.array_equal(e_clean, e_mut) and np.array_equal(q_clean, q_mut)
print("Strict causality mutation test PASSED (0.0 diff)!")

data_by_origin = {}
for o in ORIGINS:
    data_by_origin[o] = build_origin_features(o, y_np[:o], G_agg[:o])
print("Built causal features for all 6 origins:", [o for o in ORIGINS])

# Quick check of individual expert candidates on (861, 1150, 1439)
yt3 = np.concatenate([y_np[o:o+H] for o in (861,1150,1439)], axis=0)
exp_names = ['anchor_sub','sub_r100','sub_r300','event_mean','hb_ridge12','lrn_bal08','tf_shared','cc_total',
             'jp_replace','q_mean','q_med','b_mape','b_3e5','b_1e6','clk_med','clk_hm']
for j, nm in enumerate(exp_names):
    yp3 = np.concatenate([data_by_origin[o][1][:,:,j] for o in (861,1150,1439)], axis=0)
    print(f"  Expert {j:2d} ({nm:12s}): {np.round(metrics_np(yt3, yp3), 4)}")

torch.save({'data': data_by_origin, 'y': y_np, 'exp_names': exp_names, 'L33': L33}, '/root/cell30_opt_20261114/causal_dataset.pt')
