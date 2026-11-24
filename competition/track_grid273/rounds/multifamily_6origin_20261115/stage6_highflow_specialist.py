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

from run_experiments import score, resolved_rows, load_all_inputs, build_multifamily_features, make_five_risk_coeffs

class HighFlowSpecialistMLP(nn.Module):
    def __init__(self, in_dim, hid=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hid),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(hid, 48),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(48, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self, x):
        return 0.28 * torch.tanh(self.net(x).squeeze(-1))

def train_highflow_specialist(X_tr, b_tr, Y_tr, X_te, seeds=(1903, 42, 2026, 777, 999)):
    """Trained ONLY on predicted-high-flow samples (R70 >= 1e6)!
    Balances L1 (MAE), L2 (RMSE), and asymmetric 1/Y relative penalty (@1e5) specifically within high-flow regime!"""
    m = (b_tr.ravel() >= 1e6)
    X_m = X_tr[m]
    b_m = b_tr.ravel()[m]
    y_m = Y_tr.ravel()[m]
    target = np.clip((y_m - b_m) / b_m, -0.80, 1.50).astype(np.float32)

    # Exact local weights on b >= 1e6:
    # MAE term ~ b_m / mean|y_m - b_m|
    # RMSE term ~ b_m^2 / mean((y_m - b_m)^2)
    # @1e5 guard ~ (b_m / max(y_m, 1e5)) / mean(|y_m - b_m| / max(y_m, 1e5))
    e_m = np.abs(y_m - b_m)
    mae_m = np.mean(e_m)
    mse_m = np.mean((y_m - b_m) ** 2)
    mp5_m = np.mean(e_m / np.maximum(y_m, 1e5))

    ca = 0.35 * (b_m / mae_m) + 0.25 * ((b_m / np.maximum(y_m, 1e5)) / mp5_m)
    cs = 0.40 * ((b_m ** 2) / mse_m)

    device = torch.device('cuda')
    mu = X_m.mean(0, keepdims=True)
    sd = np.maximum(X_m.std(0, keepdims=True), 1e-4)
    Xtr_n = np.clip((X_m  - mu) / sd, -8.0, 8.0).astype(np.float32)
    Xte_n = np.clip((X_te - mu) / sd, -8.0, 8.0).astype(np.float32)

    xt = torch.tensor(Xtr_n, device=device)
    yt = torch.tensor(target, device=device)
    sc = float(ca.mean())
    cat = torch.tensor((ca / sc).astype(np.float32), device=device)
    cst = torch.tensor((cs / sc).astype(np.float32), device=device)
    x_eval = torch.tensor(Xte_n, device=device)

    preds = []
    N = xt.shape[0]
    for sd_i in seeds:
        torch.manual_seed(sd_i)
        model = HighFlowSpecialistMLP(X_m.shape[1], hid=96).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=1e-4)
        for ep in range(40):
            model.train()
            perm = torch.randperm(N, device=device)
            for i in range(0, N, 1024):
                idx = perm[i:i+1024]
                opt.zero_grad()
                z = model(xt[idx])
                e = z - yt[idx]
                # Slight asymmetric penalty against overprediction (e > 0) to protect @1e5!
                asym = torch.where(e > 0, 1.12, 0.92)
                loss = torch.mean(asym * cat[idx] * torch.sqrt(e * e + 0.02**2) + 0.5 * cst[idx] * e * e)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            preds.append(model(x_eval).cpu().numpy())
    return np.mean(preds, axis=0), mu, sd, [m_s for m_s in range(len(seeds))]

def main():
    t0 = time.time()
    y, parent_cell, ta, nat, nat_pred, g12, g4, heads, emp1, pack6 = load_all_inputs()
    st5 = np.load(P / 'stage5_predictions.npz')
    fb_mf = {o: build_multifamily_features(o, y[:o-290], parent_cell, pack6, nat, g12, g4, heads, emp1) for o in ORIGINS6}

    preds = {}
    for o in EVAL + [1728]:
        ix6, ch6 = resolved_rows(o, ORIGINS6)
        X6_mf = np.stack([fb_mf[s][h] for s, h in ch6]).reshape(-1, fb_mf[o].shape[-1])
        b6 = np.stack([pack6[f'r70_{s}'][h] for s, h in ch6]).astype(np.float64)
        Y6 = y[np.array(ix6) - 290]

        base_o = pack6[f'r70_{o}'].astype(np.float64)
        parent = nat_pred[f'p_{o}'].astype(np.float64)
        X_te = fb_mf[o].reshape(-1, X6_mf.shape[-1])

        z_hf, _, _, _ = train_highflow_specialist(X6_mf, b6, Y6, X_te)
        h_hf = np.maximum(base_o * (1.0 + z_hf.reshape(H, G)), 0.0)

        # Smooth gate strictly on predicted parent >= 1.5M!
        g_hf = expit((np.log10(parent + 1.0) - np.log10(1.8e6)) / 0.15)
        d_hf_25 = 0.25 * g_hf * np.clip(h_hf - parent, -0.10*parent, 0.12*parent)
        d_hf_35 = 0.35 * g_hf * np.clip(h_hf - parent, -0.12*parent, 0.15*parent)

        preds[f'hf_only25_{o}'] = parent + d_hf_25
        preds[f'hf_only35_{o}'] = parent + d_hf_35
        preds[f'cand_tri_plus_hf20_{o}'] = np.clip(st5[f'cand_tri_guarded_{o}'] + 0.20 * g_hf * np.clip(h_hf - st5[f'cand_tri_guarded_{o}'], -0.08*parent, 0.10*parent), 0.85*parent, 1.12*parent)
        preds[f'cand_step30_plus_hf20_{o}'] = np.clip(st5[f'cand_step30_disjoint3_{o}'] + 0.20 * g_hf * np.clip(h_hf - st5[f'cand_step30_disjoint3_{o}'], -0.08*parent, 0.10*parent), 0.85*parent, 1.13*parent)
        print(f"Origin {o} high-flow specialist ready in {time.time()-t0:.1f}s (n_hi={(b6.ravel()>=1e6).sum()})", flush=True)

    yy = np.concatenate([y[o-290:o-290+H] for o in EVAL], 0)
    bb = np.concatenate([nat_pred[f'p_{o}'] for o in EVAL], 0)
    gg = np.concatenate([ta[f'{o}_GPU1'] for o in EVAL], 0)
    sb = score(yy, bb); sg = score(yy, gg)

    for arm in ['hf_only25', 'hf_only35', 'cand_tri_plus_hf20', 'cand_step30_plus_hf20']:
        pp = np.concatenate([preds[f'{arm}_{o}'] for o in EVAL], 0)
        m = score(yy, pp)
        gb = 100.0 * (1.0 - m / sb)
        gg_pct = 100.0 * (1.0 - m / sg)
        wins = [100.0 * (1.0 - score(y[o-290:o-290+H], preds[f'{arm}_{o}']) / score(y[o-290:o-290+H], nat_pred[f'p_{o}'])) for o in EVAL]
        min_w = float(min(w.min() for w in wins))
        print(f"\n=== {arm} | min_win={min_w:.4f}% | min_pooled_bal={gb.min():.4f}% | min_pooled_gpu1={gg_pct.min():.4f}% ===")
        print("  Pooled vs BAL_NAT(%):", np.round(gb, 4))
        print("  Pooled vs GPU1   (%):", np.round(gg_pct, 4))
        for o, w in zip(EVAL, wins):
            print(f"  Win {o} vs BAL_NAT(%):", np.round(w, 4))

    np.savez_compressed(P / 'stage6_predictions.npz', **preds)

if __name__ == '__main__':
    main()