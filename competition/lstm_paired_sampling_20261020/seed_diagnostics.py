"""Fixed-seed sensitivity only; never changes the preregistered three-seed mean."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from audit import metrics

root = Path(__file__).resolve().parent
origins = [576,720,864,1008,1152,1439]
truth = pd.read_csv(root.parent/"lstm_scratch/data/cell_217_train.csv").iloc[:,1:].to_numpy(np.float64)
rows = []
for name in ["paired_zero","iid_zero"]:
    for seed in [42,1903,2026]:
        ratios = []
        for o in origins:
            p = np.load(root/f"runs/final/{name}/{seed}/{o}.npy", allow_pickle=False)
            reference = np.load(root.parent/f"volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3/{o}.npy", allow_pickle=False)
            ratios.append(metrics(truth[o:o+289],p)/metrics(truth[o:o+289],reference))
        x = np.array(ratios)
        rows.append(dict(candidate=name, seed=seed, ratios=x.tolist(),
            mean_gain_percent=float(100*(1-x.mean())),
            improved_metric_means=int((x.mean(0)<1-1e-8).sum()),
            winning_windows=int((x.mean(1)<1-1e-8).sum()),
            worst_regression_percent=float(100*(x.max()-1))))
report = dict(purpose="Diagnostic only; all 3 seeds remain equally weighted before the gate.",
              no_seed_selection=True, rows=rows)
(root/"runs/seed_diagnostics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")
print(json.dumps([{k:v for k,v in x.items() if k!="ratios"} for x in rows]))
