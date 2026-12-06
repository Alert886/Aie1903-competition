"""Generate reviewable local results without selecting a model or changing frozen evidence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .core import read_json,write_json,METRICS

def build(out):
    out=Path(out); reports=out/'reports'; reports.mkdir(parents=True,exist_ok=True)
    rows=[]
    for p in out.rglob('summary.json'):
        if 'reports' in p.parts: continue
        s=read_json(p)
        if s['scores']:
            rows.append({'run':str(p.parent.relative_to(out)),'model':s['config']['model'],
                         'seed':s['config']['seed'],'origin':s['origin'],'best_epoch':s['best_epoch'],
                         'parameters':s['parameters'],**{k:s['scores'][k] for k in METRICS}})
    frame=pd.DataFrame(rows); frame.to_csv(reports/'experiment_scores.csv',index=False)
    status={'experiments_with_development_scores':len(rows),'frozen':(out/'frozen.json').exists(),
            'audit_complete':(out/'audit.json').exists(),'candidate_exists':(out/'candidate.csv').exists(),
            'limitations':['The development folds overlap.','The entire historical dataset has been inspected before.',
                           'Official hidden labels are unavailable.','Foundation-model pretraining costs are unknown.']}
    if (out/'budget.json').exists(): status['budget']=read_json(out/'budget.json')
    if status['audit_complete']:
        a=read_json(out/'audit.json'); status['audit']={k:a[k] for k in ['scores','reference','decision']}
        comparison=pd.DataFrame([a['reference'],a['scores']],index=['Current recreated fusion','Frozen scratch LSTM'])[METRICS]
        comparison.to_csv(reports/'audit_comparison.csv')
        pd.DataFrame(a['diagnostics']['per_cell']).assign(cell=[f'Cell_{i:03}' for i in range(1,218)]).to_csv(reports/'audit_per_cell.csv',index=False)
        pd.DataFrame(a['diagnostics']['horizon_chunks']).to_csv(reports/'audit_horizon_chunks.csv',index=False)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ax=comparison.div(comparison.iloc[0]).T.plot.bar(figsize=(10,4),rot=0)
        ax.axhline(1,color='gray',linestyle='--'); ax.set_ylabel('Error / fusion error (lower is better)')
        ax.figure.tight_layout(); ax.figure.savefig(reports/'audit_relative_errors.png',dpi=180); plt.close(ax.figure)
    write_json(reports/'status.json',status)
    return status
