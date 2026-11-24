import os, time, json
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from chronos.chronos2.preprocess import from_data_frame

torch.manual_seed(1903)
np.random.seed(1903)
device = torch.device('cuda')

H, G = 289, 273
o = 336

g_df = pd.read_csv('/root/cell30_opt_20261114/refs/grid_train.csv')
c_df = pd.read_csv('/ai/aie1903/work/r83_reconstruction_v1/competition/round48_cell30_causal_state_20261104/prefix_1728.csv')
m_df = pd.read_csv('/root/cell30_opt_20261114/refs/grid_cell_membership.csv')

gv = g_df.iloc[:, 1:].to_numpy(np.float64)   # strictly slice [:o] only!
cv = c_df.iloc[:, 1:].to_numpy(np.float64)   # strictly slice [:o] only!
g_cols, c_cols = list(g_df.columns[1:]), list(c_df.columns[1:])
parent_cell = np.zeros(G, dtype=np.int32)
for _, r in m_df.iterrows():
    parent_cell[g_cols.index(r['grid_id'])] = c_cols.index(r['cell_id'])

# ==============================================================================
# 1) G2 at origin 336 (strictly causal < 336!)
# ==============================================================================
c30_bundle = np.load('/root/cell30_opt_20261114/upgraded_6origin_bundle.npz')
t_idx = np.arange(1728 + H)
slot = (t_idx - 2) % 288
day_num = (t_idx - 2) // 288
is_wknd = ((day_num == -1) | (day_num == 0) | (day_num == 6)).astype(np.float32)
fourier4 = np.column_stack([v for k in (1,2,3,4) for v in (np.sin(2*np.pi*k*slot/288.0), np.cos(2*np.pi*k*slot/288.0))])

def fit_irls_1d(X, y_t, w_b, reg_m, iters=10):
    wn = w_b / np.mean(w_b)
    beta = np.linalg.solve((X.T * wn) @ X + reg_m, (X.T * wn) @ y_t)
    for _ in range(iters):
        yh = np.maximum(X @ beta, 0.0)
        wt = wn / np.maximum(np.abs(y_t - yh), np.maximum(0.05 * np.mean(y_t), 250.0))
        wt /= wt.mean()
        beta = np.linalg.solve((X.T * wt) @ X + reg_m, (X.T * wt) @ y_t)
    return beta

t0 = time.time()
c_pred_med = 0.50*c30_bundle[f'sub_med_{o}'] + 0.25*c30_bundle[f'm4_ftl_{o}'] + 0.15*c30_bundle[f'lrn_bal_{o}'] + 0.10*c30_bundle[f'hb_r12_{o}']
c_pred_l2  = 0.45*c30_bundle[f'q_mean_{o}']  + 0.35*c30_bundle[f'ev_mean_{o}'] + 0.20*c30_bundle[f'tfm_tot_{o}']

p_l1 = np.zeros((H, G), dtype=np.float64)
p_l2 = np.zeros((H, G), dtype=np.float64)
sk   = np.zeros(G, dtype=np.float64)
rec  = np.exp((np.arange(o) - o) / 1152.0)
cut  = 240 # 240 train, 96 internal CV within [:336]

for gi in range(G):
    ci = parent_cell[gi]
    yg = gv[:o, gi]
    def mkX(c_series, ts, te):
        cs = np.maximum(c_series, 100.0)[:, None]
        return np.hstack([np.ones((len(cs), 1)), cs / 1e6, np.sqrt(cs / 1e6), fourier4[ts:te], is_wknd[ts:te, None]])

    Xa = mkX(cv[:o, ci], 0, o)
    reg = np.eye(Xa.shape[1]) * 3.0; reg[0, 0] = 1e-4; reg[-1, -1] = 25.0

    b_cv = fit_irls_1d(Xa[:cut], yg[:cut], rec[:cut], reg, iters=8)
    mae_cv = np.mean(np.abs(yg[cut:] - np.maximum(Xa[cut:] @ b_cv, 0.0)))
    mae_nv = np.mean(np.abs(yg[cut:] - np.median(yg[:cut]))) + 1.0
    sk[gi] = max(0.0, 1.0 - mae_cv / mae_nv)

    b1 = fit_irls_1d(Xa, yg, rec, reg, iters=10)
    b2 = np.linalg.solve((Xa.T * (rec/rec.mean())) @ Xa + reg, (Xa.T * (rec/rec.mean())) @ yg)
    ar_l1 = np.median(yg[-12:] - np.maximum(Xa[-12:] @ b1, 0.0))
    ar_l2 = np.mean(yg[-12:] - np.maximum(Xa[-12:] @ b2, 0.0))
    dec = np.exp(-np.arange(H) / 12.0)

    p_l1[:, gi] = np.maximum(mkX(c_pred_med[:, ci], o, o+H) @ b1 + dec * ar_l1, 0.0)
    p_l2[:, gi] = np.maximum(mkX(c_pred_l2[:, ci],  o, o+H) @ b2 + dec * ar_l2, 0.0)

print(f"G2 origin 336 ready in {time.time()-t0:.1f}s")

# ==============================================================================
# 2) G1 at origin 336 (strictly causal < 336! Since o=336 < 2*H=578, zero-shot cross-learning Chronos-2 with covariates!)
# Wait: check if min_past=47 allows fit or if zero-shot cross-learning is cleaner:
# In train_g1_g2.py at o=625, context_length = min(1152, 625-289)=336, min_past=96.
# At o=336, 336 - 289 = 47, so min_past=36 with context_length=288 works cleanly! Let's run exact same recipe with min_past=36!
# ==============================================================================
ts_full = pd.date_range('2024-11-30 23:50:00', periods=1728+H, freq='5min')
cal_cols = {
    'sin1': np.sin(2*np.pi*slot/288.0).astype(np.float32),
    'cos1': np.cos(2*np.pi*slot/288.0).astype(np.float32),
    'sin2': np.sin(4*np.pi*slot/288.0).astype(np.float32),
    'cos2': np.cos(4*np.pi*slot/288.0).astype(np.float32),
    'is_wknd': is_wknd,
}
known_names = list(cal_cols.keys())
log_c = np.log(np.maximum(cv[:o], 100.0)).astype(np.float32)
net_tot = np.log(np.sum(cv[:o], axis=1) + 1000.0).astype(np.float32)

pipe_base = Chronos2Pipeline.from_pretrained('/ai/aie1903/models/chronos2', device_map='cuda', dtype=torch.bfloat16)
g_transforms = {
    'asinh20k': (lambda y: np.arcsinh(np.maximum(y, 0.0) / 20000.0), lambda z: np.maximum(20000.0 * np.sinh(np.clip(z, 0.0, 8.5)), 0.0)),
    'pow25':    (lambda y: (np.maximum(y, 0.0) + 16.0) ** 0.25,      lambda z: np.maximum(np.maximum(z, 2.0) ** 4 - 16.0, 0.0)),
}

ch2_336 = {}
for tr_nm, (fwd_f, inv_f) in g_transforms.items():
    rows_tr, rows_fu = [], []
    for gi in range(G):
        ci = parent_cell[gi]
        d_tr = {
            'item_id': f'Grid_{gi:03d}',
            'timestamp': ts_full[:o],
            'target': fwd_f(gv[:o, gi]).astype(np.float32),
            'parent_cell': log_c[:o, ci],
            'net_tot': net_tot[:o],
            'active': (gv[:o, gi] > 0).astype(np.float32),
        }
        for kn in known_names: d_tr[kn] = cal_cols[kn][:o]
        d_fu = {'item_id': f'Grid_{gi:03d}', 'timestamp': ts_full[o:o+H]}
        for kn in known_names: d_fu[kn] = cal_cols[kn][o:o+H]
        rows_tr.append(pd.DataFrame(d_tr))
        rows_fu.append(pd.DataFrame(d_fu))

    df_tr = pd.concat(rows_tr, ignore_index=True)
    df_fu = pd.concat(rows_fu, ignore_index=True)
    fit_p  = from_data_frame(df_tr, target_columns=['target'], prediction_length=H, known_covariates_names=known_names)
    pred_p = from_data_frame(df_tr, target_columns=['target'], prediction_length=H, future_df=df_fu)

    q_zs = pipe_base.predict(pred_p, prediction_length=H, batch_size=128, cross_learning=True)
    q_zs_arr = inv_f(np.stack([t[0].float().cpu().numpy() for t in q_zs], axis=-1))

    torch.manual_seed(1903)
    np.random.seed(1903)
    pipe_ft = pipe_base.fit(
        inputs=fit_p,
        prediction_length=H,
        finetune_mode='full',
        context_length=47,
        learning_rate=2.0e-5,
        num_steps=120,
        batch_size=64,
        min_past=36,
        output_dir=f'/tmp/grid_ch2_{tr_nm}_{o}',
        remove_printer_callback=True,
    )
    q_ft = pipe_ft.predict(pred_p, prediction_length=H, batch_size=128, cross_learning=True)
    q_ft_arr = inv_f(np.stack([t[0].float().cpu().numpy() for t in q_ft], axis=-1))
    del pipe_ft
    torch.cuda.empty_cache()

    ch2_336[tr_nm] = np.maximum.accumulate(0.30 * q_zs_arr + 0.70 * q_ft_arr, axis=0)
    print(f"G1 {tr_nm} origin 336 ready in {time.time()-t0:.1f}s", flush=True)

np.savez_compressed(
    '/root/grid273_round_20261115/inputs/g1_g2_origin336.npz',
    td_l1_336=p_l1.astype(np.float32),
    td_l2_336=p_l2.astype(np.float32),
    td_sk_336=sk.astype(np.float32),
    ch2_asinh20k_336=ch2_336['asinh20k'].astype(np.float32),
    ch2_pow25_336=ch2_336['pow25'].astype(np.float32),
)
print("SAVED g1_g2_origin336.npz OK", flush=True)
