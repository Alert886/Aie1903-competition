import time, numpy as np, pandas as pd, torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1903)
np.random.seed(1903)
device = torch.device('cuda')

H, G = 289, 273
g_df = pd.read_csv('/root/cell30_opt_20261114/refs/grid_train.csv')
c_df = pd.read_csv('/ai/aie1903/work/r83_reconstruction_v1/competition/round48_cell30_causal_state_20261104/prefix_1728.csv')
m_df = pd.read_csv('/root/cell30_opt_20261114/refs/grid_cell_membership.csv')
gv = g_df.iloc[:, 1:].to_numpy(np.float64)
cv = c_df.iloc[:, 1:].to_numpy(np.float64)
g_cols, c_cols = list(g_df.columns[1:]), list(c_df.columns[1:])
parent_cell = np.array([c_cols.index(m_df.loc[m_df['grid_id']==g, 'cell_id'].values[0]) for g in g_cols], dtype=np.int32)

t_idx = np.arange(1728 + H)
slot = (t_idx - 2) % 288
day_num = (t_idx - 2) // 288
is_wknd = ((day_num == -1) | (day_num == 0) | (day_num == 6)).astype(np.float32)
fourier6 = np.column_stack([v for k in range(1,7) for v in (np.sin(2*np.pi*k*slot/288.0), np.cos(2*np.pi*k*slot/288.0))]).astype(np.float32)

# Read HeavyGridiTransformer class directly from /root/grid273_opt_20261114/train_g4.py!
src = open('/root/grid273_opt_20261114/train_g4.py').read()
cls_code = src.split('def train_g4_heavy_grids')[0].split('class HeavyGridiTransformer')[1]
exec('class HeavyGridiTransformer' + cls_code, globals())

pack6 = np.load('/root/grid273_round_20261115/inputs/six_origin_foundation_pack.npz')

def train_g4(origin, seeds=(1903, 42, 2026)):
    gv_vis = gv[:origin]
    cv_vis = cv[:origin]
    heavy_idx = np.argsort(gv_vis.mean(0))[-80:]
    p_cells = parent_cell[heavy_idx]

    def mk_win(t0):
        hg = np.arcsinh(gv_vis[t0-288:t0, heavy_idx] / 50000.0)
        bl = hg.mean(0)
        hgn = hg - bl[None, :]
        pm = hgn.reshape(24, 12, 80).mean(1).T
        ps = hgn.reshape(24, 12, 80).std(1).T
        l12 = hgn[-12:].T
        hc = np.log(np.maximum(cv_vis[t0-288:t0, p_cells], 100.0))
        hcn = (hc - hc.mean(0, keepdims=True)).reshape(24, 12, 80).mean(1).T
        co = np.r_[fourier6[t0], is_wknd[t0], is_wknd[min(t0+144, len(is_wknd)-1)]]
        xg = np.concatenate([pm, ps, l12, hcn, np.broadcast_to(co[None, :], (80, 14))], axis=1).astype(np.float32)
        cf = np.concatenate([fourier6[t0:t0+H], is_wknd[t0:t0+H, None], (np.arange(H, dtype=np.float32)/H)[:, None], np.exp(-np.arange(H, dtype=np.float32)/18.0)[:, None]], axis=1).astype(np.float32)
        return xg, cf, bl.astype(np.float32)

    step = 1 if origin == 336 else 4
    min_lead = 12 if origin == 336 else 36
    starts = list(range(288, origin - min_lead + 1, step))
    Xl, CFl, BLl, Yl, Ml = [], [], [], [], []
    for t0 in starts:
        xg, cf, bl = mk_win(t0)
        vh = min(H, origin - t0)
        yt = np.zeros((H, 80), dtype=np.float32); mk = np.zeros((H, 80), dtype=np.float32)
        yt[:vh] = gv_vis[t0:t0+vh, heavy_idx]
        mk[:vh] = 1.0
        Xl.append(xg); CFl.append(cf); BLl.append(bl); Yl.append(yt); Ml.append(mk)

    Xt = torch.tensor(np.stack(Xl), device=device)
    CFt = torch.tensor(np.stack(CFl), device=device)
    BLt = torch.tensor(np.stack(BLl), device=device)[:, None, :]
    Yt = torch.tensor(np.stack(Yl), device=device)
    Mt = torch.tensor(np.stack(Ml), device=device)

    xg_te, cf_te, bl_te = mk_win(origin)
    X_te = torch.tensor(xg_te[None], device=device)
    CF_te = torch.tensor(cf_te[None], device=device)
    BL_te = torch.tensor(bl_te[None, None, :], device=device)

    out1_s, out2_s = [], []
    epochs = 45 if origin == 336 else 80
    for sd in seeds:
        torch.manual_seed(sd)
        net = HeavyGridiTransformer(80, d_model=128, n_heads=4).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
        N = Xt.shape[0]
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(N, device=device)
            for i in range(0, N, 64):
                idb = perm[i:i+64]
                opt.zero_grad()
                o1, o2 = net(Xt[idb], CFt[idb])
                p1 = 50000.0 * torch.sinh(torch.clamp(BLt[idb] + o1, 0.0, 9.0))
                p2 = 50000.0 * torch.sinh(torch.clamp(BLt[idb] + o2, 0.0, 9.0))
                yb, mb = Yt[idb], Mt[idb]
                den = mb.sum().clamp(min=1.0)
                l1 = (mb * torch.abs(p1 - yb)).sum() / den / 3.5e5
                l2 = torch.sqrt((mb * (p2 - yb)**2).sum() / den + 1.0) / 1.2e6
                loss = l1 + l2 + 0.25 * torch.sqrt((mb * (p1 - yb)**2).sum() / den + 1.0) / 1.2e6
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            o1, o2 = net(X_te, CF_te)
            out1_s.append((50000.0 * torch.sinh(torch.clamp(BL_te + o1, 0.0, 9.0)))[0].cpu().numpy())
            out2_s.append((50000.0 * torch.sinh(torch.clamp(BL_te + o2, 0.0, 9.0)))[0].cpu().numpy())

    base_o = pack6[f'r70_{origin}'].astype(np.float64)
    full1, full2 = base_o.copy(), base_o.copy()
    full1[:, heavy_idx] = np.mean(out1_s, 0)
    full2[:, heavy_idx] = np.mean(out2_s, 0)
    return full1, full2

t0 = time.time()
out = {}
for o in (336, 625):
    l1, l2 = train_g4(o)
    out[f'g4_l1_{o}'] = l1.astype(np.float32)
    out[f'g4_l2_{o}'] = l2.astype(np.float32)
    print(f"Finished G4 origin {o} in {time.time()-t0:.1f}s", flush=True)

np.savez_compressed('/root/grid273_round_20261115/inputs/g4_origin336_625.npz', **out)
print("SAVED g4_origin336_625.npz OK", flush=True)
