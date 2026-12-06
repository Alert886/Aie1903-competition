import os, sys, time, json
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit

P = Path('/root/grid273_round_20261115')
OPT = Path('/root/grid273_opt_20261114')
ORIGINS6 = [336, 625, 861, 1150, 1439, 1728]
EVAL = [861, 1150, 1439]
H, G = 289, 273

from run_experiments import (
    score, resolved_rows, load_all_inputs, build_multifamily_features,
    make_five_risk_coeffs, train_mlp_five_risk
)

def build_pseudo_balanced(o, pack6, nat, g12, g4):
    w = np.array(json.loads((OPT / 'native_frozen.json').read_text())['weights'], dtype=np.float64)
    b = pack6[f'r70_{o}'].astype(np.float64)
    e = [
        nat[f'q50_{o}'], nat[f'mean_{o}'], nat[f'b10000_{o}'], nat[f'b100000_{o}'],
        0.5*g12[f'ch2_asinh20k_{o}'][10] + 0.5*g12[f'ch2_pow25_{o}'][10],
        g4[f'g4_l1_{o}'], g4[f'g4_l2_{o}'], np.minimum(b, nat[f'q50_{o}']),
    ]
    e = np.stack(e, axis=-1).astype(np.float64)
    e = np.minimum(e, b[..., None]*1.75 + 2000.0)
    e[..., 2] = np.minimum(nat[f'b10000_{o}'], b + 30000.0)
    e[..., 3] = np.minimum(nat[f'b100000_{o}'], b + 130000.0)
    e = np.maximum(e, 0.0)
    lb = np.log10(b + 1.0)
    s = expit((lb[..., None] - np.array([4., 5., 6.])) / 0.18)
    gates = np.stack([1-s[...,0], s[...,0]-s[...,1], s[...,1]-s[...,2], s[...,2]], -1)
    d = (gates[..., None] * (e - b[..., None])[..., None, :]).reshape(H, G, 32)
    return np.maximum(b + d @ w, 0.0)

class CompactRegimeGates(nn.Module):
    """Low-capacity 14-feature gating network over 5 pre-built orthogonal experts around BALANCED_NATIVE!
    Total parameters: ~280!"""
    def __init__(self, in_dim, K_exp, hid=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hid),
            nn.SiLU(),
            nn.Linear(hid, K_exp),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self, x):
        # Non-negative gates in [0, 0.35], starting near 0 via softplus(x - 2.5)!
        return 0.35 * torch.sigmoid(self.net(x) - 1.8)

def build_compact_gate_bank(o, y_prefix, parent, pack6, nat, g12, g4, heads):
    """Build 14 low-variance scale-invariant regime features + 6 orthogonal bounded expert directions around parent!"""
    b = parent.astype(np.float64)
    A = np.maximum(b, 1000.0)
    hist = y_prefix

    q_ga = g12[f'ch2_asinh20k_{o}'].astype(np.float64)
    q_gp = g12[f'ch2_pow25_{o}'].astype(np.float64)
    L21 = np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99], dtype=np.float64)
    M21 = np.diff(np.r_[0.0, 0.5*(L21[1:]+L21[:-1]), 1.0])[:, None, None]
    g1_mean = 0.5 * ((q_ga * M21).sum(0) + (q_gp * M21).sum(0))
    g1_med  = 0.5 * (q_ga[10] + q_gp[10])

    # Consensus peak lift expert (average of G1_mean, TimesFM_log_mean, nat_q60, head_mean, G4_l2)
    pk_exp = 0.25*g1_mean + 0.25*pack6[f'tfm_log_mean_{o}'] + 0.20*nat[f'q60_{o}'] + 0.15*heads[f'fwd_{o}_mean_head'] + 0.15*g4[f'g4_l2_{o}']
    # Median accuracy expert (average of G1_med, nat_q55, head_med, G2_td_l1)
    med_exp = 0.35*g1_med + 0.25*nat[f'q55_{o}'] + 0.25*heads[f'fwd_{o}_median_head'] + 0.15*g12[f'td_l1_{o}']

    # 6 strictly domain-restricted orthogonal directions relative to parent b:
    # d0: High-flow (>1.2M) upward/downward consensus peak correction, capped +/-12% of b
    g_hi = expit((np.log10(b + 1.0) - np.log10(1.2e6)) / 0.18)
    d0 = g_hi * np.clip(pk_exp - b, -0.10*b, 0.14*b)

    # d1: Mid/high (>1e5) median accuracy correction, capped +/-10% of b
    g_mh = expit((np.log10(b + 1.0) - 5.0) / 0.20)
    d1 = g_mh * np.clip(med_exp - b, -0.10*b, 0.10*b)

    # d2: Protected Masked @ 1e5 harmonic correction (active < 1.2M where p100k is confident)
    prot5 = np.maximum(1.0 - (b / 1.2e6)**2, 0.0)**2
    d2 = prot5 * np.clip(nat[f'b100000_{o}'] - b, -0.12*b, 0.08*b)

    # d3: Protected Masked @ 1e4 harmonic correction (active in [5e3, 1.2e5] where p10k is confident & p100k is LOW so we don't hurt >=1e5!)
    prot4 = np.maximum(1.0 - (b / 1.2e5)**2, 0.0)**2 * np.maximum(1.0 - nat[f'p100000_{o}']*1.5, 0.0)
    d3 = prot4 * np.clip(nat[f'b10000_{o}'] - b, -0.12*b, 0.06*b)

    # d4: Tiny-flow (< 1.5e4) downward ordinary-MAPE guard toward b1 / q25 (active only when p10k is low!)
    prot0 = np.maximum(1.0 - (b / 1.5e4)**2, 0.0)**2 * np.maximum(1.0 - nat[f'p10000_{o}']*1.5, 0.0)
    d4 = prot0 * np.clip(np.minimum(nat[f'b1_{o}'], nat[f'q25_{o}']) - b, -0.25*b, 0.0)

    # d5: Recent resolved consensus drift correction on high-flow (>1.5M)
    prior_s = [s for s in [336, 625, 861, 1150, 1439] if s < o]
    if prior_s:
        chosen = {}
        for s in prior_s:
            for h in range(min(H, o - s)): chosen[s + h] = (s, h)
        ix_r = sorted(chosen)[-144:]
        y_r = hist[np.array(ix_r) - 290]
        b_r = np.stack([pack6[f'r70_{s}'][h] for s, h in [chosen[t] for t in ix_r]])
        r_med = np.median((y_r + 2e5) / (b_r + 2e5), axis=0)
        r_mn  = (y_r.mean(0) + 5e5) / (b_r.mean(0) + 5e5)
        ratio = np.where((r_med > 1.0) & (r_mn > 1.0), np.minimum(r_med, r_mn), np.where((r_med < 1.0) & (r_mn < 1.0), np.maximum(r_med, r_mn), 1.0))
        mult = np.clip(ratio ** 0.25, 0.90, 1.12)
    else:
        mult = np.ones(G)
    g_vhi = expit((np.log10(b + 1.0) - np.log10(1.8e6)) / 0.15)
    d5 = g_vhi * b * (mult[None, :] - 1.0)

    D = np.stack([d0, d1, d2, d3, d4, d5], axis=-1).astype(np.float32) # (H, G, 6)

    # 14 compact regime features
    t = (np.arange(H) + o - 2) % 288
    last12 = np.median(hist[-min(12, len(hist)):], axis=0)
    all_mn = np.mean(hist, axis=0)
    feats = [
        np.log10(b + 1.0) / 7.0,
        nat[f'p1_{o}'],
        nat[f'p10000_{o}'],
        nat[f'p100000_{o}'],
        nat[f'p1000000_{o}'],
        np.clip((nat[f'q75_{o}'] - nat[f'q25_{o}']) / A, 0.0, 5.0),
        np.clip((pk_exp - b) / A, -2.0, 5.0),
        np.clip((med_exp - b) / A, -2.0, 5.0),
        np.broadcast_to(np.clip(np.log((last12 + 100.0) / (all_mn + 100.0)), -4.0, 4.0)[None, :], (H, G)),
        np.broadcast_to((hist == 0).mean(0)[None, :], (H, G)),
        np.broadcast_to((hist >= 1e5).mean(0)[None, :], (H, G)),
        np.broadcast_to(np.sin(2*np.pi*t/288)[:, None], (H, G)),
        np.broadcast_to(np.cos(2*np.pi*t/288)[:, None], (H, G)),
        np.broadcast_to((np.arange(H)/288.0)[:, None], (H, G)),
    ]
    X = np.stack(feats, axis=-1).astype(np.float32)
    return X, D

def fit_compact_gates(X_tr, D_tr, Y_tr, P_tr, day_slices, X_te, D_te, P_te, seeds=(1903, 42, 2026)):
    """Train 14->16->6 CompactRegimeGates with Day-Stratified Minimax Risk across past causal days!"""
    device = torch.device('cuda')
    mu = X_tr.mean(0, keepdims=True)
    sd = np.maximum(X_tr.std(0, keepdims=True), 1e-4)
    Xtr_n = np.clip((X_tr - mu) / sd, -6.0, 6.0).astype(np.float32)
    Xte_n = np.clip((X_te - mu) / sd, -6.0, 6.0).astype(np.float32)

    xt = torch.tensor(Xtr_n, device=device)
    dt = torch.tensor(D_tr, device=device)
    yt = torch.tensor(Y_tr.ravel().astype(np.float32), device=device)
    pt = torch.tensor(P_tr.ravel().astype(np.float32), device=device)
    x_eval = torch.tensor(Xte_n, device=device)
    d_eval = torch.tensor(D_te.reshape(-1, D_te.shape[-1]), device=device)

    # Precompute day-level reference metrics and masks for each causal day chunk in training!
    chunks = []
    y_np = Y_tr.ravel(); p_np = P_tr.ravel()
    for s0, s1 in day_slices:
        sl = slice(s0, s1)
        ys, ps = y_np[sl], p_np[sl]
        ref_s = score(ys, ps)
        chunks.append({
            'sl': sl,
            'ref': torch.tensor(ref_s.astype(np.float32), device=device),
            'm0': torch.tensor(ys > 0, device=device),
            'm4': torch.tensor(ys >= 1e4, device=device),
            'm5': torch.tensor(ys >= 1e5, device=device),
            'iy0': torch.tensor(np.where(ys > 0, 100.0 / np.maximum(ys, 1.0), 0.0).astype(np.float32), device=device),
            'iy4': torch.tensor(np.where(ys >= 1e4, 100.0 / np.maximum(ys, 1.0), 0.0).astype(np.float32), device=device),
            'iy5': torch.tensor(np.where(ys >= 1e5, 100.0 / np.maximum(ys, 1.0), 0.0).astype(np.float32), device=device),
        })

    preds = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = CompactRegimeGates(X_tr.shape[1], D_tr.shape[1], hid=16).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160, eta_min=2e-4)
        for ep in range(160):
            model.train()
            opt.zero_grad()
            gates = model(xt) # (N, 6)
            pred_all = torch.clamp(pt + (gates * dt).sum(-1), min=0.0)

            day_losses = []
            all_vecs = []
            for ch in chunks:
                sl = ch['sl']
                pr = pred_all[sl]; pb = pt[sl]; yb = yt[sl]
                eps = 1.0 + 0.0015 * yb
                ae_n = torch.sqrt((pr - yb)**2 + eps**2) - eps
                ae_o = torch.sqrt((pb - yb)**2 + eps**2) - eps
                r0 = (ae_n.mean() - ae_o.mean()) / ch['ref'][0]
                r1 = (torch.sqrt(((pr - yb)**2).mean() + 1.0) - torch.sqrt(((pb - yb)**2).mean() + 1.0)) / ch['ref'][1]
                r2 = torch.clamp(((ae_n * ch['iy0'])[ch['m0']].mean() - (ae_o * ch['iy0'])[ch['m0']].mean()) / ch['ref'][2], min=-0.010)
                r3 = ((ae_n * ch['iy4'])[ch['m4']].mean() - (ae_o * ch['iy4'])[ch['m4']].mean()) / ch['ref'][3]
                r4 = ((ae_n * ch['iy5'])[ch['m5']].mean() - (ae_o * ch['iy5'])[ch['m5']].mean()) / ch['ref'][4]
                v = torch.stack([r0, r1, r2, r3, r4])
                all_vecs.append(v)
                # Penalize worst metric on EACH training day!
                tau = 0.0012
                day_losses.append(0.40 * v.mean() + 0.60 * tau * torch.logsumexp(v / tau, dim=0))

            loss = torch.stack(day_losses).mean() + 0.008 * (gates ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            g_te = model(x_eval)
            p_te = torch.clamp(torch.tensor(P_te.ravel(), device=device) + (g_te * d_eval).sum(-1), min=0.0)
            preds.append(p_te.cpu().numpy().reshape(P_te.shape))
    return np.mean(preds, axis=0)

def main():
    t0 = time.time()
    y, parent_cell, ta, nat, nat_pred, g12, g4, heads, emp1, pack6 = load_all_inputs()
    st1 = np.load(P / 'stage1_predictions.npz')

    p_parent = {o: nat_pred[f'p_{o}'].astype(np.float64) for o in [861, 1150, 1439, 1728]}
    p_parent[336] = build_pseudo_balanced(336, pack6, nat, g12, g4)
    p_parent[625] = build_pseudo_balanced(625, pack6, nat, g12, g4)

    banks = {o: build_compact_gate_bank(o, y[:o-290], p_parent[o], pack6, nat, g12, g4, heads) for o in ORIGINS6}
    print(f"Compact banks built in {time.time()-t0:.1f}s", flush=True)

    preds = {}
    for o in EVAL + [1728]:
        ix, ch = resolved_rows(o, ORIGINS6)
        X_tr = np.stack([banks[s][0][h] for s, h in ch]).reshape(-1, 14)
        D_tr = np.stack([banks[s][1][h] for s, h in ch]).reshape(-1, 6)
        P_tr = np.stack([p_parent[s][h] for s, h in ch])
        Y_tr = y[np.array(ix) - 290]

        # Split ix into ~1-day (~260-288 timestamp) contiguous causal blocks for day-stratified minimax!
        T = len(ix)
        n_days = max(2, round(T / 260))
        edges = np.linspace(0, T, n_days + 1, dtype=int)
        day_slices = [(edges[i]*G, edges[i+1]*G) for i in range(n_days)]

        X_te, D_te = banks[o]
        p_cg = fit_compact_gates(X_tr.reshape(-1, 14), D_tr, Y_tr, P_tr, day_slices, X_te.reshape(-1, 14), D_te, p_parent[o])
        preds[f'compact_gate6_{o}'] = p_cg

        # Also test combining CompactRegimeGates with Stage 1 6-origin Multi-Family MLP (arm3_mf_mlp) + old 5-origin LGB (ctrl_5orig)!
        # Notice:
        # - ctrl_5orig had Win 861 RMSE +0.433%
        # - arm3_mf_mlp had Win 861/1150/1439 MAE +0.21/+0.27/+0.22% and Win 1150/1439 RMSE +0.22/+0.33%
        # - compact_gate6 directly optimizes all 5 metrics day-by-day!
        parent = p_parent[o]
        conf5 = np.maximum(2.0 * nat[f'p100000_{o}'] - 1.0, 0.0) ** 2
        prot5 = np.maximum(1.0 - (parent / 1e6) ** 2, 0.0) ** 2
        d_m5  = np.clip(conf5 * prot5 * (nat[f'b100000_{o}'] - parent), -0.035*parent, 0.035*parent)

        p_mlp_lgb = 0.55 * st1[f'arm3_mf_mlp_{o}'] + 0.45 * st1[f'ctrl_5orig_{o}'] + d_m5
        preds[f'mlp_ctrl_m100k_{o}'] = p_mlp_lgb
        preds[f'tri_family_blend_{o}'] = 0.50 * p_cg + 0.50 * p_mlp_lgb
        preds[f'cg_plus_mlp_{o}'] = 0.60 * p_cg + 0.40 * (st1[f'arm3_mf_mlp_{o}'] + d_m5)
        print(f"Origin {o} compact gate trained in {time.time()-t0:.1f}s (T={T}, n_days={n_days})", flush=True)

    yy = np.concatenate([y[o-290:o-290+H] for o in EVAL], 0)
    bb = np.concatenate([nat_pred[f'p_{o}'] for o in EVAL], 0)
    gg = np.concatenate([ta[f'{o}_GPU1'] for o in EVAL], 0)
    sb = score(yy, bb); sg = score(yy, gg)

    for arm in ['compact_gate6', 'mlp_ctrl_m100k', 'tri_family_blend', 'cg_plus_mlp']:
        pp = np.concatenate([preds[f'{arm}_{o}'] for o in EVAL], 0)
        m = score(yy, pp)
        gb = 100.0 * (1.0 - m / sb)
        gg_pct = 100.0 * (1.0 - m / sg)
        wins = [100.0 * (1.0 - score(y[o-290:o-290+H], preds[f'{arm}_{o}']) / score(y[o-290:o-290+H], nat_pred[f'p_{o}'])) for o in EVAL]
        min_w = min(w.min() for w in wins)
        print(f"\n=== {arm} (min_win_metric={min_w:.4f}%) ===")
        print("  Pooled vs BAL_NAT(%):", np.round(gb, 4), "| vs GPU1(%):", np.round(gg_pct, 4))
        for o, w in zip(EVAL, wins):
            print(f"  Win {o} vs BAL_NAT(%):", np.round(w, 4))

    np.savez_compressed(P / 'stage3_predictions.npz', **preds)

if __name__ == '__main__':
    main()