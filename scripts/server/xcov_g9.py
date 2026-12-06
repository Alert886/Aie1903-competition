"""Round 1: cross-track covariate variants for Cell. Validation origins 861/1150/1439 use pseudo-R84 grid val preds as the
future grid covariate; final 1728 uses GCAND7. Outputs quantiles (.3,.4,.5,.6,.7) per variant.
  c2_sum   : Chronos-2, covariates = member-grid sum + clock + weekend   (baseline v2 of round 0)
  c2_ind   : Chronos-2, covariates = each member grid separately (<=10) + clock + weekend
  c2_joint : Chronos-2, all 30 cells as one multivariate target, covariates = 30 grid sums + clock + weekend
  c2_logsum: Chronos-2 on log1p target with log1p grid-sum covariate (+clock, weekend), back-transformed
  tf_sum   : TimesFM3 with grid-sum + clock + weekend covariates"""
import glob, sys, time, traceback, numpy as np, pandas as pd, torch
for pk in ['timesfm3']:
    for d in glob.glob(f'/ai/aie1903/.cache/uv/archive-v0/*/{pk}'): sys.path.append(d.rsplit('/', 1)[0])
from chronos import Chronos2Pipeline
W = '/ai/aie1903/work/cl_opt/'; H = 289; QL = [0.3, 0.4, 0.5, 0.6, 0.7]
dc = pd.read_csv('/ai/aie1903/work/cell30_deep_upgrade_20261119/cell_30_train.csv'); Yc = dc.iloc[:, 1:].to_numpy(np.float32)
Yg = pd.read_csv(glob.glob('/ai/aie1903/work/**/grid_train.csv', recursive=True)[0]).iloc[:, 1:].to_numpy(np.float32)
Mx = np.load(W + 'Mx.npy').astype(np.float32); PS = np.load(W + 'pseudoR84.npy').astype(np.float32); G7 = pd.read_csv(W + 'gcand9.csv').iloc[:, 1:].to_numpy(np.float32)
S_hist = Yg @ Mx; T = Yc.shape[0]
ts = pd.date_range(pd.to_datetime(dc.iloc[0, 0]), periods=T + H, freq='5min'); wk = (ts.dayofweek >= 5).astype(np.float32)
ph = (ts.hour * 60 + ts.minute).to_numpy() / 1440 * 2 * np.pi; cs = np.sin(ph).astype(np.float32); cc = np.cos(ph).astype(np.float32)
members = [np.where(Mx[:, j] > 0)[0] for j in range(30)]
c2 = Chronos2Pipeline.from_pretrained('/ai/aie1903/models/chronos2', device_map='cuda')
def base_cov(o): return {'wk': wk[:o], 'cs': cs[:o], 'cc': cc[:o]}, {'wk': wk[o:o + H], 'cs': cs[o:o + H], 'cc': cc[o:o + H]}
def run_c2(ins, n_var=1):
    q, m = c2.predict_quantiles(ins, prediction_length=H, quantile_levels=QL, batch_size=16)
    return q
def c2_sum(o, Gf, log=False):
    Sf = Gf @ Mx; ins = []
    for j in range(30):
        pc, fc = base_cov(o)
        if log: pc['S'] = np.log1p(S_hist[:o, j]); fc['S'] = np.log1p(Sf[:, j]); tgt = np.log1p(Yc[:o, j])
        else: pc['S'] = S_hist[:o, j]; fc['S'] = Sf[:, j]; tgt = Yc[:o, j]
        ins.append({'target': tgt, 'past_covariates': pc, 'future_covariates': fc})
    q = run_c2(ins); out = np.stack([qq[0].float().cpu().numpy() for qq in q], 1)
    return np.expm1(out) if log else out
def c2_ind(o, Gf):
    ins = []
    for j in range(30):
        pc, fc = base_cov(o)
        mem = list(members[j][:10])
        for slot in range(10):
            if slot < len(mem): g = mem[slot]; pc[f'g{slot}'] = Yg[:o, g]; fc[f'g{slot}'] = Gf[:, g]
            else: pc[f'g{slot}'] = np.zeros(o, np.float32); fc[f'g{slot}'] = np.zeros(H, np.float32)
        ins.append({'target': Yc[:o, j], 'past_covariates': pc, 'future_covariates': fc})
    q = run_c2(ins); return np.stack([qq[0].float().cpu().numpy() for qq in q], 1)
def c2_joint(o, Gf):
    Sf = Gf @ Mx; pc, fc = base_cov(o)
    for j in range(30): pc[f'S{j}'] = S_hist[:o, j]; fc[f'S{j}'] = Sf[:, j]
    q = run_c2([{'target': Yc[:o].T, 'past_covariates': pc, 'future_covariates': fc}])
    return q[0].float().cpu().numpy().transpose(1, 0, 2)          # (30,H,Q) -> (H,30,Q)
out = {}; t0 = time.time()
out['c2_ind_1728'] = c2_ind(1728, G7); out['c2_sum_1728'] = c2_sum(1728, G7)
np.savez_compressed(W + 'xcov_g9_cell.npz', **out); print('saved', round(time.time() - t0), flush=True)
