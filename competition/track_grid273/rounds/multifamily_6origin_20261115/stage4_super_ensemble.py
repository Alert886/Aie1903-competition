import os, sys, time, json
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
from scipy.special import expit

P = Path('/root/grid273_round_20261115')
OPT = Path('/root/grid273_opt_20261114')
ORIGINS6 = [336, 625, 861, 1150, 1439, 1728]
EVAL = [861, 1150, 1439]
H, G = 289, 273
WEIGHTS = np.array([0.30, 0.30, 0.10, 0.15, 0.15], dtype=np.float64)

from run_experiments import (
    score, resolved_rows, load_all_inputs, build_old_features,
    build_multifamily_features, make_five_risk_coeffs, make_lgb_obj
)
from stage3_compact_gates import build_pseudo_balanced, build_compact_gate_bank, fit_compact_gates

class MultiScaleRiskMLP(nn.Module):
    def __init__(self, in_dim, hid=160, drop=0.15, cap=0.35):
        super().__init__()
        self.cap = cap
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hid),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.res1 = nn.Sequential(
            nn.LayerNorm(hid),
            nn.Linear(hid, hid),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hid, hid),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hid),
            nn.Linear(hid, hid // 2),
            nn.SiLU(),
            nn.Linear(hid // 2, 1),
        )
        nn.init.zeros_(self.res1[-1].weight); nn.init.zeros_(self.res1[-1].bias)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        h = self.in_proj(x)
        h = h + 0.5 * self.res1(h)
        return self.cap * torch.tanh(self.head(h).squeeze(-1))

def train_res_mlp(X_tr, target, ca, cs, X_te, seeds=(1903, 42, 2026), hid=160, epochs=32, smooth=0.025):
    device = torch.device('cuda')
    mu = X_tr.mean(0, keepdims=True)
    sd = np.maximum(X_tr.std(0, keepdims=True), 1e-4)
    Xtr_n = np.clip((X_tr - mu) / sd, -8.0, 8.0).astype(np.float32)
    Xte_n = np.clip((X_te - mu) / sd, -8.0, 8.0).astype(np.float32)

    xt = torch.tensor(Xtr_n, device=device)
    yt = torch.tensor(target.astype(np.float32), device=device)
    scale_c = float(ca.mean())
    cat = torch.tensor((ca / scale_c).astype(np.float32), device=device)
    cst = torch.tensor((cs / scale_c).astype(np.float32), device=device)
    x_eval = torch.tensor(Xte_n, device=device)

    preds = []
    N = xt.shape[0]
    batch = 4096
    for seed in seeds:
        torch.manual_seed(seed)
        model = MultiScaleRiskMLP(X_tr.shape[1], hid=hid).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(N, device=device)
            for i in range(0, N, batch):
                idx = perm[i:i+batch]
                opt.zero_grad()
                z = model(xt[idx])
                e = z - yt[idx]
                loss = torch.mean(cat[idx] * torch.sqrt(e * e + smooth * smooth) + 0.5 * cst[idx] * e * e)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            preds.append(model(x_eval).cpu().numpy())
    return np.mean(preds, axis=0)

def main():
    t0 = time.time()
    y, parent_cell, ta, nat, nat_pred, g12, g4, heads, emp1, pack6 = load_all_inputs()
    st1 = np.load(P / 'stage1_predictions.npz')
    st3 = np.load(P / 'stage3_predictions.npz')

    fb_old = {o: build_old_features(o, y[:o-290], pack6, nat) for o in ORIGINS6}
    fb_mf  = {o: build_multifamily_features(o, y[:o-290], parent_cell, pack6, nat, g12, g4, heads, emp1) for o in ORIGINS6}

    # Pre-registered clean configurations BEFORE evaluating!
    # 1) ResMLP-6orig with balanced weights [0.28, 0.34, 0.08, 0.15, 0.15] (slightly stronger L2 & masked focus)
    W_BAL2 = np.array([0.28, 0.34, 0.08, 0.15, 0.15], dtype=np.float64)
    # 2) Strong-regularized Multi-Family LightGBM on 5 origins [625..1728] (shallow depth=4, leaves=15, min_leaf=800, l2=40, feat_frac=0.65) -> prevents the tree overfitting seen earlier!
    LGB_REG = dict(
        seed=1903, num_leaves=15, max_depth=4, learning_rate=0.03, min_data_in_leaf=800,
        lambda_l2=40.0, lambda_l1=1.0, feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
        num_threads=8, verbosity=-1, deterministic=True, force_col_wise=True
    )

    preds = {}
    for o in EVAL + [1728]:
        ix6, ch6 = resolved_rows(o, ORIGINS6)
        X6_mf = np.stack([fb_mf[s][h] for s, h in ch6]).reshape(-1, fb_mf[o].shape[-1])
        b6 = np.stack([pack6[f'r70_{s}'][h] for s, h in ch6]).astype(np.float64)
        Y6 = y[np.array(ix6) - 290]
        A6 = np.maximum(b6, 1.0)
        tgt6_clp = np.clip((Y6 - b6) / A6, -1.0, 5.0).ravel().astype(np.float32)
        ca6, cs6 = make_five_risk_coeffs(Y6, b6, A6, W_BAL2)

        ix5, ch5 = resolved_rows(o, [625, 861, 1150, 1439, 1728])
        X5_mf = np.stack([fb_mf[s][h] for s, h in ch5]).reshape(-1, fb_mf[o].shape[-1])
        b5 = np.stack([pack6[f'r70_{s}'][h] for s, h in ch5]).astype(np.float64)
        Y5 = y[np.array(ix5) - 290]
        A5 = np.maximum(b5, 1.0)
        ca5, cs5 = make_five_risk_coeffs(Y5, b5, A5, W_BAL2)

        base_o = pack6[f'r70_{o}'].astype(np.float64)
        parent = nat_pred[f'p_{o}'].astype(np.float64)
        X_te_mf = fb_mf[o].reshape(-1, X6_mf.shape[-1])

        # Head 1: ResMLP-6orig (5 seeds for rock-solid variance reduction!)
        z_resmlp = train_res_mlp(X6_mf, tgt6_clp, ca6, cs6, X_te_mf, seeds=(1903, 42, 2026, 777, 999))
        h_resmlp = np.maximum(base_o + np.maximum(base_o, 1.0) * z_resmlp.reshape(H, G), 0.0)

        # Head 2: Strongly-regularized shallow Multi-Family LGB on 5 clean origins + old 5-origin LGB
        m_reg = lgb.train(dict(LGB_REG, objective=make_lgb_obj(ca5, cs5)), lgb.Dataset(X5_mf, label=np.clip((Y5-b5)/A5, -1.0, 5.0).ravel().astype(np.float32)), num_boost_round=180)
        h_reg = np.maximum(base_o + np.maximum(base_o, 1.0) * m_reg.predict(X_te_mf).reshape(H, G), 0.0)
        h_ctrl5 = st1[f'h_ctrl5_{o}'].astype(np.float64)

        # Analytical protected mask corrections (strictly disjoint regimes in predicted flow b!):
        # - Mask @ 1e5 harmonic correction: confident p100k > 0.5, protected below 1.1M
        conf5 = np.maximum(2.0 * nat[f'p100000_{o}'] - 1.0, 0.0) ** 2
        prot5 = np.maximum(1.0 - (parent / 1.1e6) ** 2, 0.0) ** 2
        d_m5  = np.clip(conf5 * prot5 * (nat[f'b100000_{o}'] - parent), -0.045*parent, 0.045*parent)

        # - Mask @ 1e4 harmonic correction: ONLY where p10k > 0.65 AND p100k < 0.08 AND b < 6e4 (strictly disjoint from >=1e5 so zero @1e5 collateral damage!)
        conf4 = np.maximum((nat[f'p10000_{o}'] - 0.65) / 0.35, 0.0) ** 2
        safe4 = np.maximum(1.0 - nat[f'p100000_{o}'] / 0.08, 0.0) ** 2 * np.maximum(1.0 - (parent / 6e4) ** 2, 0.0) ** 2
        d_m4  = np.clip(conf4 * safe4 * (nat[f'b10000_{o}'] - parent), -0.040*parent, 0.025*parent)

        # - Tiny-flow (< 5e3 & p10k < 0.08) V12/b1 downward guard (strictly disjoint from >=1e4 AND >=1e5!)
        safe0 = np.maximum(1.0 - nat[f'p10000_{o}'] / 0.08, 0.0) ** 2 * np.maximum(1.0 - (parent / 5e3) ** 2, 0.0) ** 2
        v12_o = ta[f'{o}_V12'].astype(np.float64)
        d_m0  = np.clip(0.20 * safe0 * np.minimum(v12_o - parent, 0.0), -0.15*parent, 0.0)

        # Test step sizes alpha in {0.25, 0.32, 0.40} with matching relative clip {0.10, 0.12, 0.14}
        h_super = 0.50 * h_resmlp + 0.25 * h_reg + 0.25 * h_ctrl5
        preds[f'resmlp_only_{o}'] = parent + 0.25 * np.clip(h_resmlp - parent, -0.10*parent, 0.10*parent)
        preds[f'reglgb_only_{o}'] = parent + 0.25 * np.clip(h_reg - parent, -0.10*parent, 0.10*parent)

        for tag, alpha, cap in [('a28_c11', 0.28, 0.11), ('a34_c12', 0.34, 0.12), ('a40_c14', 0.40, 0.14)]:
            d_head = alpha * np.clip(h_super - parent, -cap*parent, cap*parent)
            # Total correction strictly bounded within [-0.15*parent, +0.15*parent], zero when parent==0!
            d_tot = np.clip(d_head + d_m5 + d_m4 + d_m0, -0.15*parent, 0.15*parent)
            p_base = parent + d_tot
            preds[f'super_{tag}_{o}'] = p_base
            # Also blend 25% of compact_gate6 (day-stratified minimax regime gates!)
            preds[f'super_cg_{tag}_{o}'] = 0.75 * p_base + 0.25 * st3[f'compact_gate6_{o}']

        print(f"Origin {o} finished in {time.time()-t0:.1f}s", flush=True)

    yy = np.concatenate([y[o-290:o-290+H] for o in EVAL], 0)
    bb = np.concatenate([nat_pred[f'p_{o}'] for o in EVAL], 0)
    gg = np.concatenate([ta[f'{o}_GPU1'] for o in EVAL], 0)
    sb = score(yy, bb); sg = score(yy, gg)

    arms = ['resmlp_only', 'reglgb_only', 'super_a28_c11', 'super_a34_c12', 'super_a40_c14', 'super_cg_a28_c11', 'super_cg_a34_c12', 'super_cg_a40_c14']
    res_out = {}
    for arm in arms:
        pp = np.concatenate([preds[f'{arm}_{o}'] for o in EVAL], 0)
        m = score(yy, pp)
        gb = 100.0 * (1.0 - m / sb)
        gg_pct = 100.0 * (1.0 - m / sg)
        wins = [100.0 * (1.0 - score(y[o-290:o-290+H], preds[f'{arm}_{o}']) / score(y[o-290:o-290+H], nat_pred[f'p_{o}'])) for o in EVAL]
        min_w = float(min(w.min() for w in wins))
        res_out[arm] = {'pooled_metrics': m.tolist(), 'gain_bal_pct': gb.tolist(), 'gain_gpu1_pct': gg_pct.tolist(), 'min_win_metric_pct': min_w, 'wins': [w.tolist() for w in wins]}
        print(f"\n=== {arm} | min_win={min_w:.4f}% | min_pooled_bal={gb.min():.4f}% | min_pooled_gpu1={gg_pct.min():.4f}% ===")
        print("  Pooled vs BAL_NAT(%):", np.round(gb, 4))
        print("  Pooled vs GPU1   (%):", np.round(gg_pct, 4))
        for o, w in zip(EVAL, wins):
            print(f"  Win {o} vs BAL_NAT(%):", np.round(w, 4))

    np.savez_compressed(P / 'stage4_predictions.npz', **preds)
    (P / 'stage4_results.json').write_text(json.dumps(res_out, indent=2))

if __name__ == '__main__':
    main()