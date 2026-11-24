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

P = Path('/root/grid273_round_20261115')
OPT = Path('/root/grid273_opt_20261114')
ORIGINS = [336, 625, 861, 1150, 1439, 1728]
EVAL = [861, 1150, 1439]
H, G = 289, 273
WEIGHTS = np.array([0.30, 0.30, 0.10, 0.15, 0.15], dtype=np.float64)

def score(y, p):
    e = np.abs(y - p)
    return np.array([
        e.mean(),
        np.sqrt((e * e).mean()),
        100.0 * np.mean(e[y > 0] / y[y > 0]),
        100.0 * np.mean(e[y >= 1e4] / y[y >= 1e4]),
        100.0 * np.mean(e[y >= 1e5] / y[y >= 1e5]),
    ], dtype=np.float64)

def resolved_rows(target_o, origins_list):
    chosen = {}
    for s in origins_list:
        if s >= target_o:
            break
        for h in range(min(H, target_o - s)):
            chosen[s + h] = (s, h)
    ix = sorted(chosen)
    assert max(ix) < target_o and min(ix) >= 290 and len(ix) == len(set(ix))
    return ix, [chosen[t] for t in ix]

def load_all_inputs(y_override=None):
    w_df = pd.read_csv(OPT / 'inputs/weekday_train.csv')
    y = w_df.iloc[:, 1:].to_numpy(np.float64) if y_override is None else y_override.copy()
    assert y.shape == (1438, G)
    m_df = pd.read_csv('/root/cell30_opt_20261114/refs/grid_cell_membership.csv')
    g_cols = list(w_df.columns[1:])
    c_cols = sorted(m_df['cell_id'].unique())
    parent_cell = np.array([c_cols.index(m_df.loc[m_df['grid_id'] == g, 'cell_id'].values[0]) for g in g_cols], dtype=np.int32)

    ta = dict(np.load(OPT / 'inputs/teammate_aligned.npz'))
    nat_mix_old = dict(np.load(OPT / 'native_mixture.npz'))
    nat_pred = dict(np.load(OPT / 'native_predictions.npz'))
    g12_old = dict(np.load(OPT / 'g1_g2_trained.npz'))
    g12_336 = dict(np.load(P / 'inputs/g1_g2_origin336.npz'))
    g4_old = dict(np.load(OPT / 'g4_heavy_itrans.npz'))
    g4_early = dict(np.load(P / 'inputs/g4_origin336_625.npz'))
    heads = dict(np.load(OPT / 'inputs/heads.npz'))
    emp1 = dict(np.load(OPT / 'inputs/empirical_fwd_cache.npz'))
    pack6 = dict(np.load(P / 'inputs/six_origin_foundation_pack.npz'))

    nat = {}
    for o in ORIGINS:
        for k in ['mean', 'q25', 'q50', 'q55', 'q60', 'q75', 'b1', 'p1', 'b10000', 'p10000', 'b100000', 'p100000']:
            nat[f'{k}_{o}'] = (pack6[f'nat_{k}_336'] if o == 336 else nat_mix_old[f'{k}_{o}']).astype(np.float64)
        for k in ['q10', 'q85', 'q90', 'p1000000', 'p3000000']:
            nat[f'{k}_{o}'] = pack6[f'nat_{k}_{o}'].astype(np.float64)

    g12 = {**g12_old, **g12_336}
    g4  = {**g4_old, **g4_early}
    return y, parent_cell, ta, nat, nat_pred, g12, g4, heads, emp1, pack6

L21 = np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99], dtype=np.float64)
M21 = np.diff(np.r_[0.0, 0.5*(L21[1:]+L21[:-1]), 1.0])[:, None, None]

def build_old_features(o, y_prefix, pack6, nat):
    b = pack6[f'r70_{o}'].astype(np.float64)
    hist = y_prefix
    assert len(hist) == o - 290 and len(hist) >= 46
    A = np.maximum(b, 2000.0)
    feats = [np.log1p(b)]
    for k in ['q25', 'q50', 'q55', 'q60', 'q75', 'mean', 'b10000', 'b100000']:
        v = nat[f'{k}_{o}']
        feats.extend([np.log1p(v), np.clip((v - b) / A, -5.0, 20.0)])
    for k in ['p1', 'p10000', 'p100000']:
        feats.append(nat[f'{k}_{o}'])

    if len(hist) >= 288:
        day_buf = hist[-288:]
        for span in [3, 12, 36]:
            sm = uniform_filter1d(day_buf, size=span, axis=0, mode='wrap')
            v = sm[np.arange(H) % 288]
            feats.append(np.clip((v - b) / A, -5.0, 20.0))
    else:
        med_g = np.broadcast_to(np.median(hist, axis=0)[None, :], (H, G))
        for _ in [3, 12, 36]:
            feats.append(np.clip((med_g - b) / A, -5.0, 20.0))

    for a in [np.median(hist, 0), np.mean(hist, 0), np.std(hist, 0), np.quantile(hist, 0.9, axis=0)]:
        feats.append(np.broadcast_to(np.log1p(a)[None], b.shape))
    for a in [(hist == 0).mean(0), (hist >= 1e4).mean(0), (hist >= 1e5).mean(0)]:
        feats.append(np.broadcast_to(a[None], b.shape))
    t = (np.arange(H) + o - 2) % 288
    for f in [np.sin(2*np.pi*t/288), np.cos(2*np.pi*t/288), np.sin(4*np.pi*t/288), np.cos(4*np.pi*t/288), np.arange(H)/288.0]:
        feats.append(np.broadcast_to(f[:, None], b.shape))
    X = np.stack(feats, -1).astype(np.float32)
    assert np.isfinite(X).all()
    return X

def build_multifamily_features(o, y_prefix, parent_cell, pack6, nat, g12, g4, heads, emp1):
    X_old = build_old_features(o, y_prefix, pack6, nat)
    b = pack6[f'r70_{o}'].astype(np.float64)
    A = np.maximum(b, 2000.0)
    hist = y_prefix
    assert len(hist) == o - 290

    extra = []
    for v in [
        nat[f'q10_{o}'], nat[f'q85_{o}'], nat[f'q90_{o}'],
        pack6[f'fam13_med_median_{o}'], pack6[f'fam13_mean_median_{o}'], pack6[f'fam13_mean_max_{o}'],
        pack6[f'tfm_log_mean_{o}'], pack6[f'chr_raw_mean_{o}'], pack6[f'toto_uni_mean_{o}'],
        pack6[f'pk500_{o}'],
    ]:
        extra.append(np.clip((v - b) / A, -5.0, 20.0))
    extra.append(np.clip(pack6[f'fam13_med_std_{o}'] / A, 0.0, 10.0))
    extra.append(nat[f'p1000000_{o}'])
    extra.append(nat[f'p3000000_{o}'])

    q_ga = g12[f'ch2_asinh20k_{o}'].astype(np.float64)
    q_gp = g12[f'ch2_pow25_{o}'].astype(np.float64)
    ga_med, ga_mean, ga_85 = q_ga[10], (q_ga * M21).sum(0), q_ga[17]
    gp_med, gp_mean, gp_85 = q_gp[10], (q_gp * M21).sum(0), q_gp[17]
    for v in [ga_med, ga_mean, gp_med, gp_mean, 0.5*(ga_85 + gp_85)]:
        extra.append(np.clip((v - b) / A, -5.0, 20.0))
    extra.append(np.log1p(0.5*(ga_med + gp_med)) - np.log1p(b))

    td1 = g12[f'td_l1_{o}'].astype(np.float64)
    td2 = g12[f'td_l2_{o}'].astype(np.float64)
    tdsk = np.broadcast_to(g12[f'td_sk_{o}'].astype(np.float64)[None, :], (H, G))
    extra.append(np.clip((td1 - b) / A, -5.0, 20.0))
    extra.append(np.clip((td2 - b) / A, -5.0, 20.0))
    extra.append(tdsk)

    for v in [
        g4[f'g4_l1_{o}'].astype(np.float64),
        g4[f'g4_l2_{o}'].astype(np.float64),
        heads[f'fwd_{o}_median_head'].astype(np.float64),
        heads[f'fwd_{o}_mean_head'].astype(np.float64),
        emp1[f'{o}_masked1e4'].astype(np.float64),
        emp1[f'{o}_masked1e5'].astype(np.float64),
    ]:
        extra.append(np.clip((v - b) / A, -5.0, 20.0))

    last12 = np.median(hist[-min(12, len(hist)):], axis=0)
    all_mn = np.mean(hist, axis=0)
    drop_vs_hist = np.log((last12 + 100.0) / (all_mn + 100.0))
    drop_vs_b0   = np.log((last12 + 100.0) / (b[0] + 100.0))
    extra.append(np.broadcast_to(np.clip(drop_vs_hist, -6.0, 6.0)[None, :], (H, G)))
    extra.append(np.broadcast_to(np.clip(drop_vs_b0,   -6.0, 6.0)[None, :], (H, G)))

    if len(hist) >= 432:
        rec144  = hist[-144:].mean(0)
        prev144 = hist[-144-288:-288].mean(0)
        dod_log = np.log((rec144 + 5e4) / (prev144 + 5e4))
    else:
        dod_log = np.zeros(G)
    extra.append(np.broadcast_to(np.clip(dod_log, -2.0, 2.0)[None, :], (H, G)))

    prior_s = [s for s in [336, 625, 861, 1150, 1439] if s < o]
    if prior_s:
        chosen = {}
        for s in prior_s:
            for h in range(min(H, o - s)): chosen[s + h] = (s, h)
        ix_r = sorted(chosen)[-144:]
        y_r = hist[np.array(ix_r) - 290]
        b_r = np.stack([pack6[f'r70_{s}'][h] for s, h in [chosen[t] for t in ix_r]])
        bias_med = np.log(np.median((y_r + 1e5) / (b_r + 1e5), axis=0))
        bias_mn  = np.log((y_r.mean(0) + 2e5) / (b_r.mean(0) + 2e5))
    else:
        bias_med = np.zeros(G)
        bias_mn  = np.zeros(G)
    extra.append(np.broadcast_to(np.clip(bias_med, -2.0, 2.0)[None, :], (H, G)))
    extra.append(np.broadcast_to(np.clip(bias_mn,  -2.0, 2.0)[None, :], (H, G)))

    cell_b = np.zeros((H, 30), dtype=np.float64)
    cell_m = np.zeros((H, 30), dtype=np.float64)
    for ci in range(30):
        idx_c = (parent_cell == ci)
        cell_b[:, ci] = b[:, idx_c].sum(1)
        cell_m[:, ci] = nat[f'mean_{o}'][:, idx_c].sum(1)
    cb_g = cell_b[:, parent_cell]
    cm_g = cell_m[:, parent_cell]
    extra.append(np.log((b + 100.0) / (cb_g + 1000.0)))
    extra.append(np.clip((cm_g - cb_g) / np.maximum(cb_g, 1e4), -2.0, 5.0))

    X_ext = np.concatenate([X_old, np.stack(extra, -1).astype(np.float32)], axis=-1)
    assert np.isfinite(X_ext).all(), "Non-finite multifamily feature!"
    return X_ext

def make_five_risk_coeffs(Y, b, A, weights=WEIGHTS):
    yy = Y.ravel(); aa = A.ravel(); n = len(yy)
    ref = score(Y, b)
    ca = weights[0] * aa / ref[0]
    for j, m in [(2, yy > 0), (3, yy >= 1e4), (4, yy >= 1e5)]:
        ca[m] += 100.0 * weights[j] * n * aa[m] / (m.sum() * yy[m] * ref[j])
    cs = weights[1] * (aa ** 2) / (ref[1] ** 2)
    return ca, cs

def make_lgb_obj(ca, cs, smooth=0.03):
    def obj(pred, data):
        e = pred - data.get_label()
        s = np.sqrt(e * e + smooth * smooth)
        return ca * e / s + cs * e, ca * (smooth * smooth) / (s * s * s) + cs
    return obj

class ResidualRiskMLP(nn.Module):
    def __init__(self, in_dim, hid=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hid),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hid, hid // 2),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hid // 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self, x):
        return 0.35 * torch.tanh(self.net(x).squeeze(-1))

def train_mlp_five_risk(X_tr, target, ca, cs, X_te, seeds=(1903, 42, 2026)):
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
    smooth = 0.03
    for seed in seeds:
        torch.manual_seed(seed)
        model = ResidualRiskMLP(X_tr.shape[1], hid=128).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=1e-4)
        for ep in range(28):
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
    return np.mean(preds, axis=0), mu, sd

def main():
    t0 = time.time()
    y, parent_cell, ta, nat, nat_pred, g12, g4, heads, emp1, pack6 = load_all_inputs()

    fb_old = {o: build_old_features(o, y[:o-290], pack6, nat) for o in ORIGINS}
    fb_mf  = {o: build_multifamily_features(o, y[:o-290], parent_cell, pack6, nat, g12, g4, heads, emp1) for o in ORIGINS}
    print(f"Features built in {time.time()-t0:.1f}s | old_dim={fb_old[861].shape[-1]}, mf_dim={fb_mf[861].shape[-1]}", flush=True)

    LGB_BASE = dict(
        seed=1903, learning_rate=0.035, min_data_in_leaf=600,
        lambda_l2=15.0, lambda_l1=0.1, feature_fraction=1.0, bagging_fraction=1.0,
        num_threads=8, verbosity=-1, deterministic=True, force_col_wise=True
    )
    LGB_MF = dict(
        seed=1903, num_leaves=31, max_depth=5, learning_rate=0.032, min_data_in_leaf=500,
        lambda_l2=25.0, lambda_l1=0.5, feature_fraction=0.80, bagging_fraction=0.85, bagging_freq=1,
        num_threads=8, verbosity=-1, deterministic=True, force_col_wise=True
    )

    preds = {}
    raw_heads = {}
    for o in EVAL + [1728]:
        ix5, ch5 = resolved_rows(o, [625, 861, 1150, 1439, 1728])
        X5 = np.stack([fb_old[s][h] for s, h in ch5]).reshape(-1, fb_old[o].shape[-1])
        b5 = np.stack([pack6[f'r70_{s}'][h] for s, h in ch5]).astype(np.float64)
        Y5 = y[np.array(ix5) - 290]
        A5 = np.maximum(b5, 1.0)
        ca5, cs5 = make_five_risk_coeffs(Y5, b5, A5)

        ix6, ch6 = resolved_rows(o, ORIGINS)
        X6_old = np.stack([fb_old[s][h] for s, h in ch6]).reshape(-1, fb_old[o].shape[-1])
        X6_mf  = np.stack([fb_mf[s][h]  for s, h in ch6]).reshape(-1, fb_mf[o].shape[-1])
        b6 = np.stack([pack6[f'r70_{s}'][h] for s, h in ch6]).astype(np.float64)
        Y6 = y[np.array(ix6) - 290]
        A6 = np.maximum(b6, 1.0)
        tgt6_raw = ((Y6 - b6) / A6).ravel().astype(np.float32)
        tgt6_clp = np.clip((Y6 - b6) / A6, -1.0, 5.0).ravel().astype(np.float32)
        ca6, cs6 = make_five_risk_coeffs(Y6, b6, A6)

        base_o = pack6[f'r70_{o}'].astype(np.float64)
        parent = nat_pred[f'p_{o}'].astype(np.float64)

        m_ctrl = lgb.train(dict(LGB_BASE, num_leaves=21, max_depth=5, objective=make_lgb_obj(ca5, cs5)), lgb.Dataset(X5, label=((Y5-b5)/A5).ravel().astype(np.float32)), num_boost_round=180)
        z_ctrl = m_ctrl.predict(fb_old[o].reshape(-1, X5.shape[-1])).reshape(H, G)
        h_ctrl = np.maximum(base_o + np.maximum(base_o, 1.0) * z_ctrl, 0.0)
        raw_heads[f'h_ctrl5_{o}'] = h_ctrl
        preds[f'ctrl_5orig_{o}'] = parent + 0.25 * np.clip(h_ctrl - parent, -0.10*parent, 0.10*parent)

        m_arm1 = lgb.train(dict(LGB_BASE, num_leaves=21, max_depth=5, objective=make_lgb_obj(ca6, cs6)), lgb.Dataset(X6_old, label=tgt6_raw), num_boost_round=180)
        z_arm1 = m_arm1.predict(fb_old[o].reshape(-1, X6_old.shape[-1])).reshape(H, G)
        h_arm1 = np.maximum(base_o + np.maximum(base_o, 1.0) * z_arm1, 0.0)
        raw_heads[f'h_arm1_{o}'] = h_arm1
        preds[f'arm1_6orig_old_{o}'] = parent + 0.25 * np.clip(h_arm1 - parent, -0.10*parent, 0.10*parent)

        m_arm2_raw = lgb.train(dict(LGB_MF, objective=make_lgb_obj(ca6, cs6)), lgb.Dataset(X6_mf, label=tgt6_raw), num_boost_round=220)
        z_arm2_raw = m_arm2_raw.predict(fb_mf[o].reshape(-1, X6_mf.shape[-1])).reshape(H, G)
        h_arm2_raw = np.maximum(base_o + np.maximum(base_o, 1.0) * z_arm2_raw, 0.0)
        raw_heads[f'h_lgb_raw_{o}'] = h_arm2_raw
        preds[f'arm2_mf_lgb_raw_{o}'] = parent + 0.25 * np.clip(h_arm2_raw - parent, -0.10*parent, 0.10*parent)

        m_arm2 = lgb.train(dict(LGB_MF, objective=make_lgb_obj(ca6, cs6)), lgb.Dataset(X6_mf, label=tgt6_clp), num_boost_round=220)
        z_arm2 = m_arm2.predict(fb_mf[o].reshape(-1, X6_mf.shape[-1])).reshape(H, G)
        h_arm2 = np.maximum(base_o + np.maximum(base_o, 1.0) * z_arm2, 0.0)
        raw_heads[f'h_lgb_clp_{o}'] = h_arm2
        preds[f'arm2_mf_lgb_clp_{o}'] = parent + 0.25 * np.clip(h_arm2 - parent, -0.10*parent, 0.10*parent)

        z_mlp, _, _ = train_mlp_five_risk(X6_mf, tgt6_clp, ca6, cs6, fb_mf[o].reshape(-1, X6_mf.shape[-1]))
        z_mlp = z_mlp.reshape(H, G)
        h_mlp = np.maximum(base_o + np.maximum(base_o, 1.0) * z_mlp, 0.0)
        raw_heads[f'h_mlp_{o}'] = h_mlp
        preds[f'arm3_mf_mlp_{o}'] = parent + 0.25 * np.clip(h_mlp - parent, -0.10*parent, 0.10*parent)

        h_ens = 0.5 * h_arm2_raw + 0.5 * h_mlp
        raw_heads[f'h_ens_{o}'] = h_ens
        preds[f'arm4_ens_{o}'] = parent + 0.25 * np.clip(h_ens - parent, -0.10*parent, 0.10*parent)
        preds[f'arm4_ens_w35_{o}'] = parent + 0.35 * np.clip(h_ens - parent, -0.12*parent, 0.12*parent)

        print(f"Origin {o} trained in {time.time()-t0:.1f}s (train rows={len(ix6)})", flush=True)

    yy = np.concatenate([y[o-290:o-290+H] for o in EVAL], 0)
    bb = np.concatenate([nat_pred[f'p_{o}'] for o in EVAL], 0)
    gg = np.concatenate([ta[f'{o}_GPU1'] for o in EVAL], 0)
    sb = score(yy, bb); sg = score(yy, gg)

    arm_names = ['ctrl_5orig', 'arm1_6orig_old', 'arm2_mf_lgb_raw', 'arm2_mf_lgb_clp', 'arm3_mf_mlp', 'arm4_ens', 'arm4_ens_w35']
    summary = {}
    for arm in arm_names:
        pp = np.concatenate([preds[f'{arm}_{o}'] for o in EVAL], 0)
        m = score(yy, pp)
        gb = 100.0 * (1.0 - m / sb)
        gg_pct = 100.0 * (1.0 - m / sg)
        wins = {}
        for o in EVAL:
            yt = y[o-290:o-290+H]
            mw = score(yt, preds[f'{arm}_{o}'])
            wins[str(o)] = (100.0 * (1.0 - mw / score(yt, nat_pred[f'p_{o}']))).tolist()
        summary[arm] = {'pooled_metrics': m.tolist(), 'gain_bal_pct': gb.tolist(), 'gain_gpu1_pct': gg_pct.tolist(), 'windows_gain_bal_pct': wins}
        print(f"\n=== {arm} ===")
        print("  Pooled vs BAL_NAT(%):", np.round(gb, 4), "| vs GPU1(%):", np.round(gg_pct, 4))
        for o in EVAL:
            print(f"  Win {o} vs BAL_NAT(%):", np.round(wins[str(o)], 4))

    np.savez_compressed(P / 'stage1_predictions.npz', **preds, **raw_heads)
    (P / 'stage1_results.json').write_text(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()