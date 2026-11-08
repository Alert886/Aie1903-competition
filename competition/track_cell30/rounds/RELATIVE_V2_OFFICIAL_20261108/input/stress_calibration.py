"""Stress predictive support assumptions and backcast a withheld scored file.

This is a retrospective model check, not independent forecasting validation.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import upgrade_scores as lib

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root
    out=root/'stress';out.mkdir(exist_ok=True);torch.set_num_threads(4)
    records=json.loads((root/'inputs/scored_files.json').read_text())
    frames=[pd.read_csv(root/'inputs'/r['filename']) for r in records]
    ps=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in records])
    original=np.load(root/'inputs/synthetic_support.npy',allow_pickle=False)
    result=json.loads((root/'results8/UPGRADE_EIGHT_REPORT.json').read_text());candidates={}
    for key in ('selected','selected_affine'):
        row=result[key];candidates[key]=np.load(root/f'results8/{row["label"]}.npy').ravel()
    rows=[]
    for width in (.8,1.25):
        folder=out/f'width_{width}';folder.mkdir(exist_ok=True)
        support=original.copy();center=np.maximum(np.median(original[:,:42],axis=1),1)
        support[:,:42]=center[:,None]*np.exp(width*np.log(np.maximum(original[:,:42],1)/center[:,None]))
        np.save(folder/'support.npy',support)
        for share in (.35,.75):
            q,fit=lib.fit(support,ps,scores,share,folder)
            if fit['score_fit_error_max_pct']>=.02:raise RuntimeError(fit)
            candidate_metrics={k:lib.risks_numpy(p,q,support).tolist() for k,p in candidates.items()}
            rows.append(dict(width=width,share=share,fit=fit,candidate_metrics=candidate_metrics))
            print('STRESS',json.dumps(rows[-1]),flush=True)
            lib.write(out/'STRESS_REPORT.json',dict(variants=rows,withheld=[]))
    withheld=[];folder=out/'withheld_last';folder.mkdir(exist_ok=True)
    for share in (.35,.75):
        q,fit=lib.fit(original,ps[:-1],scores[:-1],share,folder)
        estimate=lib.risks_numpy(ps[-1],q,original)
        withheld.append(dict(share=share,fit=fit,withheld_name=records[-1]['name'],predicted=estimate.tolist(),
                             observed=scores[-1].tolist(),prediction_error_pct=(100*(estimate/scores[-1]-1)).tolist()))
        print('WITHHELD',json.dumps(withheld[-1]),flush=True)
    lib.write(out/'STRESS_REPORT.json',dict(variants=rows,withheld=withheld,independent_validation=False,
              source_sha256=lib.sha(Path(__file__)),purpose='Predictive-support sensitivity and retrospective withheld-score backcast, not unseen-date validation.',
              gpu_calibration_models=len(rows)+len(withheld)))
if __name__=='__main__':main()
