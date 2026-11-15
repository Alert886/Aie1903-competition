import os, sys, time, json
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from scipy.special import expit

P = Path('/root/grid273_round_20261115')
OPT = Path('/root/grid273_opt_20261114')
sys.path.insert(0, str(OPT))
from train_joint import feature as exact_old_feature, CONFIG as EXACT_LGB_CONFIG

from run_experiments import (
    ORIGINS, EVAL, H, G, WEIGHTS, score, resolved_rows, load_all_inputs,
    build_multifamily_features, make_five_risk_coeffs, make_lgb_obj, ResidualRiskMLP
)
from stage3_compact_gates import build_pseudo_balanced, build_compact_gate_bank, fit_compact_gates

SEEDS10 = (1903, 42, 2026, 7, 13, 101, 314, 512, 777, 999)
SEEDS3  = (1903, 42, 2026)

def run_frozen_pipeline(y_override=None, origin_subset=None, verify_retrain=False):
    y, parent_cell, ta, nat, nat_pred, g12, g4, heads, emp1, pack6 = load_all_inputs(y_override=y_override)
    ex = dict(np.load(OPT / 'inputs/r66_extra_preds.npz'))
    nat_old_raw = dict(np.load(OPT / 'native_mixture.npz'))

    # 1) Exact 35-feature bank for 5-origin LGB (identical to balanced_transfer_20261115!)
    OS5 = [625, 861, 1150, 1439, 1728]
    fb_exact5 = {o: exact_old_feature(o, y[:o-290], ta, nat_old_raw, ex)[0] for o in OS5}

    # 2) Multi-family 70-feature bank for 6-origin 10-seed ResidualRiskMLP
    fb_mf6 = {o: build_multifamily_features(o, y[:o-290], parent_cell, pack6, nat, g12, g4, heads, emp1) for o in ORIGINS}

    # 3) Compact 14-feature Day-Stratified Minimax Regime Gate bank
    p_parent = {o: nat_pred[f'p_{o}'].astype(np.float64) for o in [861, 1150, 1439, 1728]}
    p_parent[336] = build_pseudo_balanced(336, pack6, nat, g12, g4)
    p_parent[625] = build_pseudo_balanced(625, pack6, nat, g12, g4)
    cg_banks = {o: build_compact_gate_bank(o, y[:o-290], p_parent[o], pack6, nat, g12, g4, heads) for o in ORIGINS}

    mdir = P / 'final_models'
    mdir.mkdir(exist_ok=True)

    targets_to_run = (EVAL + [1728]) if origin_subset is None else origin_subset
    out_preds = {}
    audit_meta = {}

    for o in targets_to_run:
        # --- Component 1: Exact 5-origin Expanded LightGBM (21 leaves, depth 5, 180 rounds) ---
        ix5, ch5 = resolved_rows(o, OS5)
        X5 = np.stack([fb_exact5[s][h] for s, h in ch5]).reshape(-1, fb_exact5[o].shape[-1])
        b5 = np.stack([pack6[f'r70_{s}'][h] for s, h in ch5]).astype(np.float64)
        Y5 = y[np.array(ix5) - 290]
        A5 = np.maximum(b5, 1.0)
        tgt5 = ((Y5 - b5) / A5).ravel().astype(np.float32)
        ca5, cs5 = make_five_risk_coeffs(Y5, b5, A5, WEIGHTS)

        lgb_path = mdir / f'exact_lgb5_{o}.txt'
        if verify_retrain or not lgb_path.exists():
            m_lgb = lgb.train(dict(EXACT_LGB_CONFIG, num_threads=4, num_leaves=21, max_depth=5, objective=make_lgb_obj(ca5, cs5)), lgb.Dataset(X5, label=tgt5), num_boost_round=180)
            if y_override is None and not verify_retrain:
                lgb_path.write_text(m_lgb.model_to_string(), encoding='utf-8')
        else:
            m_lgb = lgb.Booster(model_file=str(lgb_path))

        base_o = pack6[f'r70_{o}'].astype(np.float64)
        parent = p_parent[o]
        z_lgb5 = m_lgb.predict(fb_exact5[o].reshape(-1, X5.shape[-1]), num_threads=4).reshape(H, G)
        h_lgb5 = np.maximum(base_o + np.maximum(base_o, 1.0) * z_lgb5, 0.0)
        p_lgb5 = parent + 0.25 * np.clip(h_lgb5 - parent, -0.10*parent, 0.10*parent)

        # Verify previous round's exact candidate (expanded_protected_mask100k) on unmutated run!
        conf5_prev = np.maximum(2.0 * nat[f'p100000_{o}'] - 1.0, 0.0) ** 2
        prot5_prev = np.maximum(1.0 - (parent / 1e6) ** 2, 0.0) ** 2
        d_prev_m5  = np.clip(conf5_prev * prot5_prev * (nat[f'b100000_{o}'] - parent), -0.025*parent, 0.025*parent)
        out_preds[f'prev_round_exact_{o}'] = p_lgb5 + d_prev_m5

        # --- Component 2: 6-origin 10-seed Multi-Family ResidualRiskMLP ---
        ix6, ch6 = resolved_rows(o, ORIGINS)
        X6_mf = np.stack([fb_mf6[s][h] for s, h in ch6]).reshape(-1, fb_mf6[o].shape[-1])
        b6 = np.stack([pack6[f'r70_{s}'][h] for s, h in ch6]).astype(np.float64)
        Y6 = y[np.array(ix6) - 290]
        A6 = np.maximum(b6, 1.0)
        tgt6_clp = np.clip((Y6 - b6) / A6, -1.0, 5.0).ravel().astype(np.float32)
        ca6, cs6 = make_five_risk_coeffs(Y6, b6, A6, WEIGHTS)
        X_te_mf = fb_mf6[o].reshape(-1, X6_mf.shape[-1])

        device = torch.device('cuda')
        z_mlp_list = []
        for sd_i in SEEDS10:
            ckpt_p = P / f'frozen_models/mlp_{o}_s{sd_i}.pt'
            if (not verify_retrain) and (y_override is None) and ckpt_p.exists():
                ck = torch.load(ckpt_p, map_location=device, weights_only=False)
                mu, sd = ck['mu'], ck['sd']
                model = ResidualRiskMLP(X6_mf.shape[1], hid=128).to(device)
                model.load_state_dict(ck['state_dict'])
                model.eval()
                with torch.no_grad():
                    x_ev = torch.tensor(np.clip((X_te_mf - mu)/sd, -8.0, 8.0).astype(np.float32), device=device)
                    z_mlp_list.append(model(x_ev).cpu().numpy())
            else:
                mu = X6_mf.mean(0, keepdims=True)
                sd = np.maximum(X6_mf.std(0, keepdims=True), 1e-4)
                xt = torch.tensor(np.clip((X6_mf - mu)/sd, -8.0, 8.0).astype(np.float32), device=device)
                yt = torch.tensor(tgt6_clp, device=device)
                sc_c = float(ca6.mean())
                cat = torch.tensor((ca6 / sc_c).astype(np.float32), device=device)
                cst = torch.tensor((cs6 / sc_c).astype(np.float32), device=device)
                x_ev = torch.tensor(np.clip((X_te_mf - mu)/sd, -8.0, 8.0).astype(np.float32), device=device)
                torch.manual_seed(sd_i)
                model = ResidualRiskMLP(X6_mf.shape[1], hid=128).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=1e-4)
                N = xt.shape[0]
                for ep in range(28):
                    model.train()
                    perm = torch.randperm(N, device=device)
                    for i in range(0, N, 4096):
                        idx = perm[i:i+4096]
                        opt.zero_grad()
                        z = model(xt[idx]); e = z - yt[idx]
                        loss = torch.mean(cat[idx]*torch.sqrt(e*e + 0.03**2) + 0.5*cst[idx]*e*e)
                        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
                    sched.step()
                model.eval()
                with torch.no_grad():
                    z_mlp_list.append(model(x_ev).cpu().numpy())

        z_mlp10 = np.mean(z_mlp_list, axis=0).reshape(H, G)
        h_mlp10 = np.maximum(base_o + np.maximum(base_o, 1.0) * z_mlp10, 0.0)
        p_mlp10 = parent + 0.25 * np.clip(h_mlp10 - parent, -0.10*parent, 0.10*parent)

        # --- Component 3: 6-origin Day-Stratified Minimax CompactRegimeGates (3 seeds) ---
        X_cg = np.stack([cg_banks[s][0][h] for s, h in ch6]).reshape(-1, 14)
        D_cg = np.stack([cg_banks[s][1][h] for s, h in ch6]).reshape(-1, 6)
        P_cg = np.stack([p_parent[s][h] for s, h in ch6])
        T = len(ix6); n_days = max(2, round(T / 260))
        edges = np.linspace(0, T, n_days + 1, dtype=int)
        day_slices = [(edges[i]*G, edges[i+1]*G) for i in range(n_days)]
        X_te_cg, D_te_cg = cg_banks[o]
        p_cg = fit_compact_gates(X_cg, D_cg, Y6, P_cg, day_slices, X_te_cg.reshape(-1, 14), D_te_cg, parent, seeds=SEEDS3)

        # --- Component 4: Strictly Disjoint Analytical Regime Guards ---
        d_m5 = np.clip(conf5_prev * prot5_prev * (nat[f'b100000_{o}'] - parent), -0.038*parent, 0.038*parent)
        conf4 = np.maximum((nat[f'p10000_{o}'] - 0.65) / 0.35, 0.0) ** 2
        safe4 = np.maximum(1.0 - nat[f'p100000_{o}'] / 0.08, 0.0) ** 2 * np.maximum(1.0 - (parent / 6e4) ** 2, 0.0) ** 2
        d_m4  = np.clip(conf4 * safe4 * (nat[f'b10000_{o}'] - parent), -0.040*parent, 0.025*parent)
        safe0 = np.maximum(1.0 - nat[f'p10000_{o}'] / 0.08, 0.0) ** 2 * np.maximum(1.0 - (parent / 5e3) ** 2, 0.0) ** 2
        v12_o = ta[f'{o}_V12'].astype(np.float64)
        d_m0  = np.clip(0.20 * safe0 * np.minimum(v12_o - parent, 0.0), -0.15*parent, 0.0)

        # Final frozen synthesis: 55% 6-origin Multi-Family 10-seed MLP + 45% Exact 5-origin Expanded LGB + Disjoint3 + 20% Day-Minimax CompactGates!
        p_core = 0.55 * p_mlp10 + 0.45 * p_lgb5
        p_final = np.clip(0.80 * (p_core + d_m5 + d_m4 + d_m0) + 0.20 * p_cg, 0.85*parent, 1.10*parent)
        assert np.all(p_final[parent == 0] == 0.0) and np.isfinite(p_final).all()
        out_preds[f'final_{o}'] = p_final
        audit_meta[str(o)] = {'max_target_5': int(max(ix5)), 'max_target_6': int(max(ix6)), 'rows_6': int(len(ix6))}

    return out_preds, audit_meta

def main():
    t0 = time.time()
    preds, audit_meta = run_frozen_pipeline()
    y = pd.read_csv(OPT / 'inputs/weekday_train.csv').iloc[:, 1:].to_numpy(np.float64)
    nat_pred = np.load(OPT / 'native_predictions.npz')
    ta = np.load(OPT / 'inputs/teammate_aligned.npz')

    yy = np.concatenate([y[o-290:o-290+H] for o in EVAL], 0)
    bb = np.concatenate([nat_pred[f'p_{o}'] for o in EVAL], 0)
    gg = np.concatenate([ta[f'{o}_GPU1'] for o in EVAL], 0)
    pp_prev = np.concatenate([preds[f'prev_round_exact_{o}'] for o in EVAL], 0)
    pp_fin  = np.concatenate([preds[f'final_{o}'] for o in EVAL], 0)

    s_bal  = score(yy, bb)
    s_gpu1 = score(yy, gg)
    s_prev = score(yy, pp_prev)
    s_fin  = score(yy, pp_fin)

    print("Exact prev_round reproduction check:", np.round(s_prev, 6))
    print("New FINAL pooled metrics          :", np.round(s_fin, 6))
    print("Gain vs BALANCED_NATIVE (%)       :", np.round(100*(1 - s_fin/s_bal), 6))
    print("Gain vs GPU1 (%)                  :", np.round(100*(1 - s_fin/s_gpu1), 6))
    print("Gain vs PREV_ROUND_CANDIDATE (%)  :", np.round(100*(1 - s_fin/s_prev), 6))

    win_report = {}
    for o in EVAL:
        yt = y[o-290:o-290+H]
        mf = score(yt, preds[f'final_{o}'])
        gb = 100*(1 - mf/score(yt, nat_pred[f'p_{o}']))
        gg_w = 100*(1 - mf/score(yt, ta[f'{o}_GPU1']))
        gp_w = 100*(1 - mf/score(yt, preds[f'prev_round_exact_{o}']))
        win_report[str(o)] = {
            'metrics': mf.tolist(),
            'gain_balanced_pct': gb.tolist(),
            'gain_gpu1_pct': gg_w.tolist(),
            'gain_prev_candidate_pct': gp_w.tolist(),
        }
        print(f"Origin {o}: vs BAL_NAT={np.round(gb,4)} | vs GPU1={np.round(gg_w,4)} | vs PREV_CAND={np.round(gp_w,4)}")

    # Paired Circular Block Bootstrap (60-min = 12-step blocks, 273 grids jointly, stratified per window, 5000 draws, seed 1903)
    rng = np.random.default_rng(1903)
    B = 5000; blk = 12; n_blk = int(np.ceil(H / blk))
    boot_bal = np.empty((B, 5)); boot_gpu1 = np.empty((B, 5)); boot_prev = np.empty((B, 5))
    y_wins = [y[o-290:o-290+H] for o in EVAL]
    b_wins = [nat_pred[f'p_{o}'] for o in EVAL]
    g_wins = [ta[f'{o}_GPU1'] for o in EVAL]
    pr_wins = [preds[f'prev_round_exact_{o}'] for o in EVAL]
    fn_wins = [preds[f'final_{o}'] for o in EVAL]

    for b_i in range(B):
        ys, bs, gs, prs, fns = [], [], [], [], []
        for wi in range(3):
            starts = rng.integers(0, H, size=n_blk)
            idx = np.concatenate([(s + np.arange(blk)) % H for s in starts])[:H]
            ys.append(y_wins[wi][idx]); bs.append(b_wins[wi][idx]); gs.append(g_wins[wi][idx])
            prs.append(pr_wins[wi][idx]); fns.append(fn_wins[wi][idx])
        yb_s = np.concatenate(ys, 0)
        sf = score(yb_s, np.concatenate(fns, 0))
        boot_bal[b_i]  = 100.0 * (1.0 - sf / score(yb_s, np.concatenate(bs, 0)))
        boot_gpu1[b_i] = 100.0 * (1.0 - sf / score(yb_s, np.concatenate(gs, 0)))
        boot_prev[b_i] = 100.0 * (1.0 - sf / score(yb_s, np.concatenate(prs, 0)))

    ci_bal  = np.quantile(boot_bal,  [0.025, 0.975], axis=0).T.tolist()
    ci_gpu1 = np.quantile(boot_gpu1, [0.025, 0.975], axis=0).T.tolist()
    ci_prev = np.quantile(boot_prev, [0.025, 0.975], axis=0).T.tolist()
    all5_pos_bal  = float(np.mean(np.all(boot_bal > 0, axis=1)) * 100.0)
    all5_pos_gpu1 = float(np.mean(np.all(boot_gpu1 > 0, axis=1)) * 100.0)
    print("\nBootstrap 95% CI vs BALANCED_NATIVE (%):", [[round(a,4), round(b,4)] for a,b in ci_bal], f"| P(all5>0)={all5_pos_bal:.2f}%")
    print("Bootstrap 95% CI vs GPU1            (%):", [[round(a,4), round(b,4)] for a,b in ci_gpu1], f"| P(all5>0)={all5_pos_gpu1:.2f}%")
    print("Bootstrap 95% CI vs PREV_CANDIDATE  (%):", [[round(a,4), round(b,4)] for a,b in ci_prev])

    # Future-label mutation invariance + full retrain replay check at origin 1439!
    y_mut = y.copy()
    y_mut[1439-290:] = np.random.default_rng(1439).uniform(5e7, 9e8, size=y_mut[1439-290:].shape)
    preds_mut, _ = run_frozen_pipeline(y_override=y_mut, origin_subset=[1439], verify_retrain=True)
    preds_ret, _ = run_frozen_pipeline(y_override=None,  origin_subset=[1439], verify_retrain=True)
    max_diff_mut = float(np.max(np.abs(preds_mut['final_1439'] - preds['final_1439'])))
    max_diff_ret = float(np.max(np.abs(preds_ret['final_1439'] - preds['final_1439'])))
    print(f"Future-mutation retrain max diff at 1439: {max_diff_mut:.3e} | Clean retrain max diff: {max_diff_ret:.3e}")
    assert max_diff_mut == 0.0 and max_diff_ret == 0.0, f"Causality/determinism check failed: {max_diff_mut}, {max_diff_ret}"

    np.savez_compressed(P / 'final_frozen_predictions.npz', **preds)
    final_summary = {
        'name': 'MULTIFAMILY_6ORIGIN_TRI_GUARDED_20261115',
        'pooled': {
            'metrics': s_fin.tolist(),
            'gain_balanced_pct': (100*(1 - s_fin/s_bal)).tolist(),
            'gain_gpu1_pct': (100*(1 - s_fin/s_gpu1)).tolist(),
            'gain_prev_candidate_pct': (100*(1 - s_fin/s_prev)).tolist(),
        },
        'windows': win_report,
        'bootstrap_5000_60min_block': {
            'ci95_vs_balanced_pct': ci_bal,
            'ci95_vs_gpu1_pct': ci_gpu1,
            'ci95_vs_prev_candidate_pct': ci_prev,
            'prob_all5_positive_vs_balanced_pct': all5_pos_bal,
            'prob_all5_positive_vs_gpu1_pct': all5_pos_gpu1,
        },
        'causality_and_replay_checks': {
            'audit_meta': audit_meta,
            'origin1439_future_label_mutation_retrain_max_abs_diff': max_diff_mut,
            'origin1439_clean_retrain_max_abs_diff': max_diff_ret,
            'zero_parent_preserved': True,
            'relative_bound_vs_balanced_parent': [-0.15, 0.10],
            'sunday_labels_read': False,
        },
        'elapsed_sec': round(time.time() - t0, 2),
    }
    (P / 'FINAL_SUMMARY.json').write_text(json.dumps(final_summary, indent=2))
    print("FINAL PIPELINE VERIFIED AND SAVED OK!", flush=True)

if __name__ == '__main__':
    main()