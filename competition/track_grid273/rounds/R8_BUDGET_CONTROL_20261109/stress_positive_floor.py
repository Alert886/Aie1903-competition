"""Alternative predictive supports respecting the observed positive training minimum."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from grid_score_calibration import metric,prior,sha,write
from grid_floor_calibration import fit
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root;out=root/'positive_floor_stress';out.mkdir(exist_ok=True);torch.set_num_threads(4)
    records=json.loads((root/'inputs/scored_files.json').read_text());ps=np.stack([pd.read_csv(root/'inputs'/r['filename']).iloc[:,1:].to_numpy(float).ravel() for r in records]);scores=np.array([r['metrics'] for r in records])
    y=np.load(root/'results/support.npy');count=int(np.sum((y>0)&(y<1)));y=np.where((y>0)&(y<1),1.,y);np.save(out/'support.npy',y)
    tiny=np.load(root/'results/tiny_fraction.npy');proposal=json.loads((root/'prox_guard_corrected/PROX_GUARD_REPORT.json').read_text());assert proposal['selected'];rows=[]
    for label,groups in [('balanced',(.2,.2,.4,.2)),('sunday',(.1,.1,.3,.5))]:
        pr=prior(y,tiny,groups);q,record=fit(y,ps,scores,pr,label,out)
        assert record['max_score_fit_error_pct']<.1,record
        tests=[]
        for row in proposal['candidates']:
            p=root/f'prox_guard_corrected/{row["label"]}.npy'
            if not p.exists():continue
            r=metric(np.load(p).ravel(),q,y);r[1]=row['certified_rmse_upper']
            tests.append(dict(label=row['label'],metrics=r.tolist(),changes_pct=(100*(r/scores[-1]-1)).tolist(),
                              fixed_r70_gain_pct=float(100*(1-np.mean(r/scores[0])/np.mean(scores[-1]/scores[0])))))
        item=dict(label=label,fit=record,tests=tests);rows.append(item);print('POSITIVE_FLOOR_STRESS',json.dumps(item),flush=True)
        write(out/'REPORT.json',dict(variants=rows,positive_floor=1.,support_values_changed=count,official_result=None,independent_validation=False,
                                   source_sha256=sha(Path(__file__)),fit_source_sha256=sha(Path(__file__).parent/'grid_floor_calibration.py')))
    print('POSITIVE_FLOOR_COMPLETE',flush=True)
if __name__=='__main__':main()
