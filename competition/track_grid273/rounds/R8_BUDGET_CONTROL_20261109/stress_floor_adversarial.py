"""Adversarial prior tilt while preserving all eight owned aggregate scores."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from grid_score_calibration import metric,write,sha
from grid_floor_calibration import fit
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root;out=root/'stress_floor_adversarial';out.mkdir(exist_ok=True);torch.set_num_threads(4)
    records=json.loads((root/'inputs/scored_files.json').read_text());frames=[pd.read_csv(root/'inputs'/r['filename']) for r in records]
    preds=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in records]);y=np.load(root/'positive_floor_stress/support.npy')
    proposal=json.loads((root/'prox_guard_corrected/PROX_GUARD_REPORT.json').read_text());selected=proposal['selected'];new=np.load(root/f'prox_guard_corrected/{selected["label"]}.npy').ravel()
    with np.load(root/'positive_floor_stress/posterior_balanced.npz') as z:original=z['probabilities']
    inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
    relative=100*(abs(new[:,None]-y)-abs(preds[-1,:,None]-y))*inv/scores[-1,2]
    rows=[]
    for eta in (.25,1.):
        pr=np.maximum(original*np.exp(np.clip(eta*relative,-8,8)),1e-12);pr/=pr.sum(1,keepdims=True)
        q,record=fit(y,preds,scores,pr,f'adversarial_{eta}',out)
        assert record['max_score_fit_error_pct']<.1,record
        kl=float(np.mean(np.sum(q*np.log(np.maximum(q,1e-300)/np.maximum(original,1e-300)),1)))
        comparisons=[]
        for row in proposal['candidates']:
            path=root/f'prox_guard_corrected/{row["label"]}.npy'
            if not path.exists():continue
            p=np.load(path).ravel();risk=metric(p,q,y);risk[1]=row['certified_rmse_upper']
            gain=float(100*(1-np.mean(risk/scores[0])/np.mean(scores[-1]/scores[0])))
            comparisons.append(dict(label=row['label'],metrics=risk.tolist(),changes_pct=(100*(risk/scores[-1]-1)).tolist(),fixed_r70_gain_pct=gain))
        item=dict(eta=eta,fit=record,kl_from_balanced_posterior=kl,comparisons=comparisons);rows.append(item)
        write(out/'ADVERSARIAL_REPORT.json',dict(variants=rows,official_result=None,independent_validation=False,source_sha256=sha(Path(__file__))))
        print('GRID_ADVERSARIAL',json.dumps(item),flush=True)
    print('GRID_ADVERSARIAL_COMPLETE',flush=True)
if __name__=='__main__':main()
