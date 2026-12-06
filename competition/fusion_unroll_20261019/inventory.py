"""Label-free inventory of candidate native experts. Reads predictions only, never targets."""
from pathlib import Path
import json
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / 'lstm_scratch'))
from lstm_lab.core import sha

ORIGINS = [576, 720, 864, 1008, 1152, 1439, 1728]
CANDIDATES = {
    'enhanced_robust': 'lstm_robust/runs/enhanced/{o}.npy',
    'enhanced_frontier': 'fusion_frontier/runs/reference/{o}.npy',
    'chronos_asinh_c288_q35': 'foundation_scale_next/runs/raw/asinh_c288_q35/{o}.npy',
    'toto_raw_joint_c576': 'foundation_toto_20261018/runs_v2/forecasts/raw_joint_c576/{o}.npy',
    'bestpure': 'lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy',
    'log_lstm': 'lstm_robust/runs/final/lstm_{o}.npy',
    'tree': 'fusion_frontier/runs/final_models/{o}/tree.npy',
    'tree_candidate': 'fusion_frontier/runs/final_models/{o}/candidate.npy',
    'chronos_raw': 'lstm_scratch/runs/main/reference/chronos_{o}.npy',
    'timesfm_raw': 'lstm_scratch/runs/main/reference/timesfm_{o}.npy',
    'fixed_target': 'accuracy_seed_next/runs/objective_blend/equal_average/{o}.npy',
    'current_default': 'temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none/{o}.npy',
}

rows = {}
for name, pattern in CANDIDATES.items():
    rows[name] = {}
    for o in ORIGINS:
        path = PROJECT / pattern.format(o=o)
        if not path.exists():
            rows[name][o] = None
            continue
        a = np.load(path, allow_pickle=False)
        rows[name][o] = dict(path=path.relative_to(PROJECT).as_posix(), sha256=sha(path), shape=list(a.shape),
                             dtype=str(a.dtype), finite=bool(np.isfinite(a).all()),
                             min=float(np.nanmin(a)), median=float(np.nanmedian(a)))
print(json.dumps(rows, indent=1))
