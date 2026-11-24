import os, sys, time, json
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

P = Path('/root/grid273_round_20261115')
OPT = Path('/root/grid273_opt_20261114')
ORIGINS6 = [336, 625, 861, 1150, 1439, 1728]
EVAL = [861, 1150, 1439]
H, G = 289, 273
WEIGHTS = np.array([0.30, 0.30, 0.10, 0.15, 0.15], dtype=np.float64)

from run_experiments import (
    score, resolved_rows, load_all_inputs, build_multifamily_features,
    make_five_risk_coeffs, ResidualRiskMLP, train_mlp_five_risk
)

def main():
    t0 = time.time()
    y, parent_cell, ta, nat, nat_pred, g12, g4, heads, emp1, pack6 = load_all_inputs()
    st1 = np.load(P / 'stage1_predictions.npz')
    st3 = np.load(P / 'stage3_predictions.npz')
    fb_mf = {o: build_multifamily_features(o, y[:o-290], parent_cell, pack6, nat, g12, g4, heads, emp1) for o in ORIGINS6}

    SEEDS10 = (1903, 42, 2026, 7, 13, 101, 314, 512, 777, 999)
    preds = {}
    models_dir = P / 'frozen_models'
    models_dir.mkdir(exist_ok=True)

    for o in EVAL + [1728]:
        ix6, ch6 = resolved_rows(o, ORIGINS6)
        X6_mf = np.stack([fb_mf[s][h] for s, h in ch6]).reshape(-1, fb_mf[o].shape[-1])
        b6 = np.stack([pack6[f'r70_{s}'][h] for s, h in ch6]).astype(np.float64)
        Y6 = y[np.array(ix6) - 290]
        A6 = np.maximum(b6, 1.0)
        tgt6_clp = np.clip((Y6 - b6) / A6, -1.0, 5.0).ravel().astype(np.float32)
        ca6, cs6 = make_five_risk_coeffs(Y6, b6, A6, WEIGHTS)

        base_o = pack6[f'r70_{o}'].astype(np.float64)
        parent = nat_pred[f'p_{o}'].astype(np.float64)
        X_te = fb_mf[o].reshape(-1, X6_mf.shape[-1])

        # Train 10-seed shallow ResidualRiskMLP and save checkpoints!
        device = torch.device('cuda')
        mu = X6_mf.mean(0, keepdims=True)
        sd = np.maximum(X6_mf.std(0, keepdims=True), 1e-4)
        Xtr_n = np.clip((X6_mf - mu) / sd, -8.0, 8.0).astype(np.float32)
        Xte_n = np.clip((X_te  - mu) / sd, -8.0, 8.0).astype(np.float32)
        xt = torch.tensor(Xtr_n, device=device)
        yt = torch.tensor(tgt6_clp, device=device)
        sc_c = float(ca6.mean())
        cat = torch.tensor((ca6 / sc_c).astype(np.float32), device=device)
        cst = torch.tensor((cs6 / sc_c).astype(np.float32), device=device)
        x_eval = torch.tensor(Xte_n, device=device)

        z_list = []
        N = xt.shape[0]
        for sd_i in SEEDS10:
            torch.manual_seed(sd_i)
            model = ResidualRiskMLP(X6_mf.shape[1], hid=128).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=1e-4)
            for ep in range(28):
                model.train()
                perm = torch.randperm(N, device=device)
                for i in range(0, N, 4096):
                    idx = perm[i:i+4096]
                    opt.zero_grad()
                    z = model(xt[idx])
                    e = z - yt[idx]
                    loss = torch.mean(cat[idx] * torch.sqrt(e * e + 0.03**2) + 0.5 * cst[idx] * e * e)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                z_list.append(model(x_eval).cpu().numpy())
            torch.save({'state_dict': model.state_dict(), 'mu': mu, 'sd': sd}, models_dir / f'mlp_{o}_s{sd_i}.pt')

        z_mlp10 = np.mean(z_list, axis=0).reshape(H, G)
        h_mlp10 = np.maximum(base_o + np.maximum(base_o, 1.0) * z_mlp10, 0.0)
        h_ctrl5 = st1[f'h_ctrl5_{o}'].astype(np.float64)

        # Analytical strictly disjoint mask & tiny-flow guards!
        conf5 = np.maximum(2.0 * nat[f'p100000_{o}'] - 1.0, 0.0) ** 2
        prot5 = np.maximum(1.0 - (parent / 1e6) ** 2, 0.0) ** 2
        d_m5  = np.clip(conf5 * prot5 * (nat[f'b100000_{o}'] - parent), -0.038*parent, 0.038*parent)

        conf4 = np.maximum((nat[f'p10000_{o}'] - 0.65) / 0.35, 0.0) ** 2
        safe4 = np.maximum(1.0 - nat[f'p100000_{o}'] / 0.08, 0.0) ** 2 * np.maximum(1.0 - (parent / 6e4) ** 2, 0.0) ** 2
        d_m4  = np.clip(conf4 * safe4 * (nat[f'b10000_{o}'] - parent), -0.040*parent, 0.025*parent)

        safe0 = np.maximum(1.0 - nat[f'p10000_{o}'] / 0.08, 0.0) ** 2 * np.maximum(1.0 - (parent / 5e3) ** 2, 0.0) ** 2
        v12_o = ta[f'{o}_V12'].astype(np.float64)
        d_m0  = np.clip(0.20 * safe0 * np.minimum(v12_o - parent, 0.0), -0.15*parent, 0.0)

        p_m10 = parent + 0.25 * np.clip(h_mlp10 - parent, -0.10*parent, 0.10*parent)
        p_c5  = parent + 0.25 * np.clip(h_ctrl5 - parent, -0.10*parent, 0.10*parent)
        p_core = 0.55 * p_m10 + 0.45 * p_c5

        # Candidate 1: mlp10 + ctrl5 + m5 only (exact clean extension of mlp_ctrl_m100k)
        preds[f'cand_m5_{o}'] = np.clip(p_core + d_m5, 0.90*parent, 1.10*parent)
        # Candidate 2: mlp10 + ctrl5 + disjoint (m5 + m4 + m0)
        preds[f'cand_disjoint3_{o}'] = np.clip(p_core + d_m5 + d_m4 + d_m0, 0.85*parent, 1.10*parent)
        # Candidate 3: 80% cand_disjoint3 + 20% compact_gate6 (adds high-flow consensus peak lift!)
        p_cg = st3[f'compact_gate6_{o}'].astype(np.float64)
        preds[f'cand_tri_guarded_{o}'] = np.clip(0.80 * (p_core + d_m5 + d_m4 + d_m0) + 0.20 * p_cg, 0.85*parent, 1.10*parent)
        # Candidate 4: slightly stronger core step (0.30, clip 0.11) + disjoint3
        p_core30 = 0.55 * (parent + 0.30 * np.clip(h_mlp10 - parent, -0.11*parent, 0.11*parent)) + 0.45 * (parent + 0.30 * np.clip(h_ctrl5 - parent, -0.11*parent, 0.11*parent))
        preds[f'cand_step30_disjoint3_{o}'] = np.clip(p_core30 + d_m5 + d_m4 + d_m0, 0.85*parent, 1.12*parent)

        print(f"Origin {o} 10-seed MLP + candidates ready in {time.time()-t0:.1f}s", flush=True)

    yy = np.concatenate([y[o-290:o-290+H] for o in EVAL], 0)
    bb = np.concatenate([nat_pred[f'p_{o}'] for o in EVAL], 0)
    gg = np.concatenate([ta[f'{o}_GPU1'] for o in EVAL], 0)
    sb = score(yy, bb); sg = score(yy, gg)

    out = {}
    for arm in ['cand_m5', 'cand_disjoint3', 'cand_tri_guarded', 'cand_step30_disjoint3']:
        pp = np.concatenate([preds[f'{arm}_{o}'] for o in EVAL], 0)
        m = score(yy, pp)
        gb = 100.0 * (1.0 - m / sb)
        gg_pct = 100.0 * (1.0 - m / sg)
        wins = [100.0 * (1.0 - score(y[o-290:o-290+H], preds[f'{arm}_{o}']) / score(y[o-290:o-290+H], nat_pred[f'p_{o}'])) for o in EVAL]
        min_w = float(min(w.min() for w in wins))
        out[arm] = {'pooled_metrics': m.tolist(), 'gain_bal_pct': gb.tolist(), 'gain_gpu1_pct': gg_pct.tolist(), 'min_win_metric_pct': min_w, 'wins': [w.tolist() for w in wins]}
        print(f"\n=== {arm} | min_win={min_w:.4f}% | min_pooled_bal={gb.min():.4f}% | min_pooled_gpu1={gg_pct.min():.4f}% ===")
        print("  Pooled vs BAL_NAT(%):", np.round(gb, 4))
        print("  Pooled vs GPU1   (%):", np.round(gg_pct, 4))
        for o, w in zip(EVAL, wins):
            print(f"  Win {o} vs BAL_NAT(%):", np.round(w, 4))

    np.savez_compressed(P / 'stage5_predictions.npz', **preds)
    (P / 'stage5_results.json').write_text(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()