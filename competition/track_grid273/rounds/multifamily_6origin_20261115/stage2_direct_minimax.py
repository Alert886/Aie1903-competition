import os, sys, time, json
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
from scipy.ndimage import uniform_filter1d
from scipy.special import expit

P = Path('/root/grid273_round_20261115')
OPT = Path('/root/grid273_opt_20261114')
ORIGINS5 = [625, 861, 1150, 1439, 1728]
ORIGINS6 = [336, 625, 861, 1150, 1439, 1728]
EVAL = [861, 1150, 1439]
H, G = 289, 273
WEIGHTS = np.array([0.30, 0.30, 0.10, 0.15, 0.15], dtype=np.float64)

from run_experiments import (
    score, resolved_rows, load_all_inputs, build_old_features,
    make_five_risk_coeffs, make_lgb_obj, ResidualRiskMLP, train_mlp_five_risk
)

L21 = np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99], dtype=np.float64)
M21 = np.diff(np.r_[0.0, 0.5*(L21[1:]+L21[:-1]), 1.0])[:, None, None]

def build_clean5_multifamily(o, y_prefix, parent_cell, pack6, nat, g12, g4, heads, emp1):
    """Strictly causal multi-family bank on ORIGINS5 = [625, 861, 1150, 1439, 1728], where EVERY origin has >=335 weekday rows!"""
    assert o >= 625
    hist = y_prefix
    assert len(hist) == o - 290 and len(hist) >= 335

    # Exact 33 old features (with A = max(b, 2000) identical to train_joint.py!)
    b = pack6[f'r70_{o}'].astype(np.float64)
    A = np.maximum(b, 2000.0)
    feats = [np.log1p(b)]
    for k in ['q25', 'q50', 'q55', 'q60', 'q75', 'mean', 'b10000', 'b100000']:
        v = nat[f'{k}_{o}']
        feats.extend([np.log1p(v), np.clip((v - b) / A, -5.0, 20.0)])
    for k in ['p1', 'p10000', 'p100000']:
        feats.append(nat[f'{k}_{o}'])
    for span in [3, 12, 36]:
        sm = uniform_filter1d(hist[-288:], size=span, axis=0, mode='wrap')
        v = sm[np.arange(H) % 288]
        feats.append(np.clip((v - b) / A, -5.0, 20.0))
    for a in [np.median(hist, 0), np.mean(hist, 0), np.std(hist, 0), np.quantile(hist, 0.9, axis=0)]:
        feats.append(np.broadcast_to(np.log1p(a)[None], b.shape))
    for a in [(hist == 0).mean(0), (hist >= 1e4).mean(0), (hist >= 1e5).mean(0)]:
        feats.append(np.broadcast_to(a[None], b.shape))
    t = (np.arange(H) + o - 2) % 288
    for f in [np.sin(2*np.pi*t/288), np.cos(2*np.pi*t/288), np.sin(4*np.pi*t/288), np.cos(4*np.pi*t/288), np.arange(H)/288.0]:
        feats.append(np.broadcast_to(f[:, None], b.shape))

    # Clean, stationary multi-family features (all identically trained across 625..1728!)
    q_ga = g12[f'ch2_asinh20k_{o}'].astype(np.float64)
    q_gp = g12[f'ch2_pow25_{o}'].astype(np.float64)
    ga_med, ga_mean, ga_85 = q_ga[10], (q_ga * M21).sum(0), q_ga[17]
    gp_med, gp_mean, gp_85 = q_gp[10], (q_gp * M21).sum(0), q_gp[17]

    td1 = g12[f'td_l1_{o}'].astype(np.float64)
    td2 = g12[f'td_l2_{o}'].astype(np.float64)
    tdsk = np.broadcast_to(g12[f'td_sk_{o}'].astype(np.float64)[None, :], (H, G))

    for v in [
        nat[f'q10_{o}'], nat[f'q85_{o}'], nat[f'q90_{o}'],
        pack6[f'fam13_med_median_{o}'], pack6[f'fam13_mean_median_{o}'], pack6[f'fam13_mean_max_{o}'],
        pack6[f'tfm_log_mean_{o}'], pack6[f'chr_raw_mean_{o}'], pack6[f'toto_uni_mean_{o}'],
        pack6[f'pk500_{o}'],
        ga_med, ga_mean, gp_med, gp_mean, 0.5*(ga_85 + gp_85),
        td1, td2,
        g4[f'g4_l1_{o}'].astype(np.float64),
        g4[f'g4_l2_{o}'].astype(np.float64),
        heads[f'fwd_{o}_median_head'].astype(np.float64),
        heads[f'fwd_{o}_mean_head'].astype(np.float64),
        emp1[f'{o}_masked1e4'].astype(np.float64),
        emp1[f'{o}_masked1e5'].astype(np.float64),
    ]:
        feats.append(np.clip((v - b) / A, -5.0, 20.0))

    feats.append(np.clip(pack6[f'fam13_med_std_{o}'] / A, 0.0, 10.0))
    feats.append(nat[f'p1000000_{o}'])
    feats.append(nat[f'p3000000_{o}'])
    feats.append(tdsk)

    # Past-only resolved Y/R70 error bias using 336..o-1 (AVAILABLE FOR EVERY o >= 625! At o=625 uses 336..624 = 289 steps!)
    chosen = {}
    for s in [336, 625, 861, 1150, 1439]:
        if s >= o: break
        for h in range(min(H, o - s)): chosen[s + h] = (s, h)
    ix_r = sorted(chosen)[-144:]
    y_r = hist[np.array(ix_r) - 290]
    b_r = np.stack([pack6[f'r70_{s}'][h] for s, h in [chosen[t] for t in ix_r]])
    bias_med = np.log(np.median((y_r + 1e5) / (b_r + 1e5), axis=0))
    bias_mn  = np.log((y_r.mean(0) + 2e5) / (b_r.mean(0) + 2e5))
    feats.append(np.broadcast_to(np.clip(bias_med, -2.0, 2.0)[None, :], (H, G)))
    feats.append(np.broadcast_to(np.clip(bias_mn,  -2.0, 2.0)[None, :], (H, G)))

    # Sudden drop detector (last 12 observed steps vs historical mean & vs b[0])
    last12 = np.median(hist[-12:], axis=0)
    all_mn = np.mean(hist, axis=0)
    feats.append(np.broadcast_to(np.clip(np.log((last12 + 100.0) / (all_mn + 100.0)), -6.0, 6.0)[None, :], (H, G)))
    feats.append(np.broadcast_to(np.clip(np.log((last12 + 100.0) / (b[0] + 100.0)), -6.0, 6.0)[None, :], (H, G)))

    # Parent-cell context
    cell_b = np.zeros((H, 30), dtype=np.float64)
    cell_m = np.zeros((H, 30), dtype=np.float64)
    for ci in range(30):
        idx_c = (parent_cell == ci)
        cell_b[:, ci] = b[:, idx_c].sum(1)
        cell_m[:, ci] = nat[f'mean_{o}'][:, idx_c].sum(1)
    cb_g = cell_b[:, parent_cell]
    cm_g = cell_m[:, parent_cell]
    feats.append(np.log((b + 100.0) / (cb_g + 1000.0)))
    feats.append(np.clip((cm_g - cb_g) / np.maximum(cb_g, 1e4), -2.0, 5.0))

    X = np.stack(feats, -1).astype(np.float32)
    assert np.isfinite(X).all()
    return X

class DirectJointOptimizer(nn.Module):
    """End-to-end differentiable bounded residual head DIRECTLY around BALANCED_NATIVE parent!"""
    def __init__(self, in_dim, hid=128, cap_rel=0.08):
        super().__init__()
        self.cap_rel = cap_rel
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hid),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(hid, 64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self, x):
        return self.cap_rel * torch.tanh(self.net(x).squeeze(-1))

def build_pseudo_balanced_625(pack6, nat, g12, g4):
    """Construct exact same regional structure at o=625 using frozen native_frozen.json weights anchored on R70_625!"""
    w = np.array(json.loads((OPT / 'native_frozen.json').read_text())['weights'], dtype=np.float64)
    b = pack6['r70_625'].astype(np.float64)
    # Note: at 625, V12 is approximated by R70_625 (or b1_625 on tiny); all other 7 experts are exact!
    e = [
        nat['q50_625'], nat['mean_625'], nat['b10000_625'], nat['b100000_625'],
        0.5*g12['ch2_asinh20k_625'][10] + 0.5*g12['ch2_pow25_625'][10],
        g4['g4_l1_625'], g4['g4_l2_625'], np.minimum(b, nat['q50_625']),
    ]
    e = np.stack(e, axis=-1).astype(np.float64)
    e = np.minimum(e, b[..., None]*1.75 + 2000.0)
    e[..., 2] = np.minimum(nat['b10000_625'], b + 30000.0)
    e[..., 3] = np.minimum(nat['b100000_625'], b + 130000.0)
    e = np.maximum(e, 0.0)
    lb = np.log10(b + 1.0)
    s = expit((lb[..., None] - np.array([4., 5., 6.])) / 0.18)
    gates = np.stack([1-s[...,0], s[...,0]-s[...,1], s[...,1]-s[...,2], s[...,2]], -1)
    d = (gates[..., None] * (e - b[..., None])[..., None, :]).reshape(H, G, 32)
    return np.maximum(b + d @ w, 0.0)

def train_direct_parent_mlp(X_tr, Y_tr, P_tr, X_te, P_te, cap_rel=0.075, seeds=(1903, 42, 2026)):
    """Directly minimizes exact smooth 5-metric competition loss of P_parent * (1 + delta(X))!
    Notice: when P_parent = 0, P_parent * (1 + delta) = 0 automatically!
    And every sample moves by AT MOST +/- cap_rel * P_parent!"""
    device = torch.device('cuda')
    mu = X_tr.mean(0, keepdims=True)
    sd = np.maximum(X_tr.std(0, keepdims=True), 1e-4)
    Xtr_n = np.clip((X_tr - mu) / sd, -8.0, 8.0).astype(np.float32)
    Xte_n = np.clip((X_te - mu) / sd, -8.0, 8.0).astype(np.float32)

    y_f = Y_tr.ravel().astype(np.float64)
    p_f = P_tr.ravel().astype(np.float64)
    ref = score(Y_tr, P_tr)
    n = len(y_f)

    # Exact per-sample derivatives wrt relative movement u = (pred - p_f) / p_f -> pred - y = (p_f - y_f) + p_f * u!
    # We compute exact loss directly on pred = p_f * (1 + u) in full-batch or large-minibatch GPU optimization!
    xt = torch.tensor(Xtr_n, device=device)
    yt = torch.tensor(y_f.astype(np.float32), device=device)
    pt = torch.tensor(p_f.astype(np.float32), device=device)
    x_eval = torch.tensor(Xte_n, device=device)

    m0 = torch.tensor((y_f > 0), device=device)
    m4 = torch.tensor((y_f >= 1e4), device=device)
    m5 = torch.tensor((y_f >= 1e5), device=device)
    inv_y0 = torch.tensor(np.where(y_f > 0, 100.0 / np.maximum(y_f, 1.0), 0.0).astype(np.float32), device=device)
    inv_y4 = torch.tensor(np.where(y_f >= 1e4, 100.0 / np.maximum(y_f, 1.0), 0.0).astype(np.float32), device=device)
    inv_y5 = torch.tensor(np.where(y_f >= 1e5, 100.0 / np.maximum(y_f, 1.0), 0.0).astype(np.float32), device=device)
    s_ref = torch.tensor(ref.astype(np.float32), device=device)

    # Equalized + minimax-aware 5-metric loss!
    # Look! Instead of fixed linear weights where 1% MAPE gain hides -0.05% @1e5 loss,
    # we minimize: mean(rel_risks) + 0.5 * softplus_max(rel_risks - 1.0) on LARGE batches (32768 points = ~113 timestamps * 273 grids)!
    preds = []
    N = xt.shape[0]
    batch = min(N, 32768)
    for seed in seeds:
        torch.manual_seed(seed)
        model = DirectJointOptimizer(X_tr.shape[1], hid=128, cap_rel=cap_rel).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=1e-4)
        for ep in range(60):
            model.train()
            perm = torch.randperm(N, device=device)
            for i in range(0, N, batch):
                idx = perm[i:i+batch]
                opt.zero_grad()
                u = model(xt[idx])
                pred = pt[idx] * (1.0 + u)
                pb   = pt[idx]
                yb   = yt[idx]

                # Smooth absolute error (Huber/Charbonnier with scale-adaptive eps = 1.0 + 0.002*yb)
                eps = 1.0 + 0.002 * yb
                ae_new = torch.sqrt((pred - yb)**2 + eps**2) - eps
                ae_old = torch.sqrt((pb   - yb)**2 + eps**2) - eps

                r_mae  = (ae_new.mean() - ae_old.mean()) / s_ref[0]
                r_rmse = (torch.sqrt(((pred - yb)**2).mean() + 1.0) - torch.sqrt(((pb - yb)**2).mean() + 1.0)) / s_ref[1]
                r_mp   = ((ae_new * inv_y0[idx])[m0[idx]].mean() - (ae_old * inv_y0[idx])[m0[idx]].mean()) / s_ref[2]
                r_m4   = ((ae_new * inv_y4[idx])[m4[idx]].mean() - (ae_old * inv_y4[idx])[m4[idx]].mean()) / s_ref[3]
                r_m5   = ((ae_new * inv_y5[idx])[m5[idx]].mean() - (ae_old * inv_y5[idx])[m5[idx]].mean()) / s_ref[4]

                # Note: ordinary MAPE can easily drop 5% by shrinking everything, hurting MAE/RMSE/@1e5!
                # Cap ordinary MAPE reward at -0.008 (0.8% gain) so the network focuses 100% of remaining capacity on MAE, RMSE, @1e4, @1e5, while strictly penalizing ANY degradation > 0!
                r_mp_capped = torch.clamp(r_mp, min=-0.008)
                vec = torch.stack([r_mae, r_rmse, r_mp_capped, r_m4, r_m5])
                # Smooth minimax + equal-weight sum + L2 regularization on u!
                tau = 0.0015
                minimax = tau * torch.logsumexp(vec / tau, dim=0)
                loss = 0.45 * vec.mean() + 0.55 * minimax + 0.02 * (u * u).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            u_te = model(x_eval).cpu().numpy().reshape(P_te.shape)
            preds.append(P_te * (1.0 + u_te))
    return np.mean(preds, axis=0)

def main():
    t0 = time.time()
    y, parent_cell, ta, nat, nat_pred, g12, g4, heads, emp1, pack6 = load_all_inputs()
    fb5 = {o: build_clean5_multifamily(o, y[:o-290], parent_cell, pack6, nat, g12, g4, heads, emp1) for o in ORIGINS5}
    p_parent = {o: nat_pred[f'p_{o}'].astype(np.float64) for o in [861, 1150, 1439, 1728]}
    p_parent[625] = build_pseudo_balanced_625(pack6, nat, g12, g4)
    print(f"Clean5 features built in {time.time()-t0:.1f}s | dim={fb5[861].shape[-1]}", flush=True)

    LGB_CLEAN = dict(
        seed=1903, num_leaves=23, max_depth=5, learning_rate=0.032, min_data_in_leaf=500,
        lambda_l2=25.0, lambda_l1=0.5, feature_fraction=0.80, bagging_fraction=0.85, bagging_freq=1,
        num_threads=8, verbosity=-1, deterministic=True, force_col_wise=True
    )

    preds = {}
    for o in EVAL + [1728]:
        ix, ch = resolved_rows(o, ORIGINS5)
        X_tr = np.stack([fb5[s][h] for s, h in ch]).reshape(-1, fb5[o].shape[-1])
        b_tr = np.stack([pack6[f'r70_{s}'][h] for s, h in ch]).astype(np.float64)
        P_tr = np.stack([p_parent[s][h] for s, h in ch]).astype(np.float64)
        Y_tr = y[np.array(ix) - 290]
        A_tr = np.maximum(b_tr, 1.0)
        ca, cs = make_five_risk_coeffs(Y_tr, b_tr, A_tr)

        X_te = fb5[o].reshape(-1, X_tr.shape[-1])
        base_o = pack6[f'r70_{o}'].astype(np.float64)
        parent = p_parent[o]

        # Arm A: Clean5 Multi-Family LightGBM (R70-anchored)
        m_lgb = lgb.train(dict(LGB_CLEAN, objective=make_lgb_obj(ca, cs)), lgb.Dataset(X_tr, label=((Y_tr-b_tr)/A_tr).ravel().astype(np.float32)), num_boost_round=190)
        h_lgb = np.maximum(base_o + np.maximum(base_o, 1.0) * m_lgb.predict(X_te).reshape(H, G), 0.0)
        preds[f'clean5_mf_lgb_{o}'] = parent + 0.25 * np.clip(h_lgb - parent, -0.10*parent, 0.10*parent)

        # Arm B: Clean5 Multi-Family MLP (R70-anchored)
        z_mlp, _, _ = train_mlp_five_risk(X_tr, np.clip((Y_tr-b_tr)/A_tr, -1.0, 5.0).ravel(), ca, cs, X_te)
        h_mlp = np.maximum(base_o + np.maximum(base_o, 1.0) * z_mlp.reshape(H, G), 0.0)
        preds[f'clean5_mf_mlp_{o}'] = parent + 0.25 * np.clip(h_mlp - parent, -0.10*parent, 0.10*parent)

        # Arm C: Direct Minimax Parent-Anchored Neural Optimizer (cap_rel=0.075)
        p_dir = train_direct_parent_mlp(X_tr, Y_tr, P_tr, X_te, parent, cap_rel=0.075)
        preds[f'direct_minimax_mlp_{o}'] = p_dir

        # Arm D: Protected mask100k correction on top of Arm A+B+C combinations
        conf5 = np.maximum(2.0 * nat[f'p100000_{o}'] - 1.0, 0.0) ** 2
        prot5 = np.maximum(1.0 - (parent / 1e6) ** 2, 0.0) ** 2
        d_m5  = np.clip(conf5 * prot5 * (nat[f'b100000_{o}'] - parent), -0.03*parent, 0.03*parent)

        preds[f'direct_plus_m100k_{o}'] = p_dir + d_m5
        preds[f'hybrid_lgb_mlp_dir_{o}'] = 0.50 * p_dir + 0.25 * preds[f'clean5_mf_lgb_{o}'] + 0.25 * preds[f'clean5_mf_mlp_{o}'] + d_m5

        print(f"Origin {o} finished in {time.time()-t0:.1f}s (train T={len(ix)})", flush=True)

    yy = np.concatenate([y[o-290:o-290+H] for o in EVAL], 0)
    bb = np.concatenate([nat_pred[f'p_{o}'] for o in EVAL], 0)
    gg = np.concatenate([ta[f'{o}_GPU1'] for o in EVAL], 0)
    sb = score(yy, bb); sg = score(yy, gg)

    for arm in ['clean5_mf_lgb', 'clean5_mf_mlp', 'direct_minimax_mlp', 'direct_plus_m100k', 'hybrid_lgb_mlp_dir']:
        pp = np.concatenate([preds[f'{arm}_{o}'] for o in EVAL], 0)
        m = score(yy, pp)
        gb = 100.0 * (1.0 - m / sb)
        gg_pct = 100.0 * (1.0 - m / sg)
        print(f"\n=== {arm} ===")
        print("  Pooled vs BAL_NAT(%):", np.round(gb, 4), "| vs GPU1(%):", np.round(gg_pct, 4))
        for o in EVAL:
            yt = y[o-290:o-290+H]
            gw = 100.0 * (1.0 - score(yt, preds[f'{arm}_{o}']) / score(yt, nat_pred[f'p_{o}']))
            print(f"  Win {o} vs BAL_NAT(%):", np.round(gw, 4))

    np.savez_compressed(P / 'stage2_predictions.npz', **preds)

if __name__ == '__main__':
    main()