import argparse,json
from pathlib import Path
import numpy as np
from grid_score_calibration import write
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root
    original=json.loads((root/'prox_guard_corrected/PROX_GUARD_REPORT.json').read_text());floor=json.loads((root/'positive_floor_stress/REPORT.json').read_text());stress=json.loads((root/'stress_corrected/ADVERSARIAL_REPORT.json').read_text())
    scores=np.array([r['metrics'] for r in json.loads((root/'inputs/scored_files.json').read_text())]);rows=[]
    for row in original['candidates']:
        if not (root/f'prox_guard_corrected/{row["label"]}.npy').exists():continue
        risks=list(row['expected_metrics_with_rmse_upper'])
        for variant in floor['variants']:risks.append(next(t['metrics'] for t in variant['tests'] if t['label']==row['label']))
        for variant in stress['variants']:risks.append(next(t['metrics'] for t in variant['comparisons'] if t['label']==row['label']))
        risks=np.array(risks);gain=100*(1-(risks/scores[0]).mean(1)/np.mean(scores[-1]/scores[0]));changes=100*(risks/scores[-1]-1)
        rows.append(dict(label=row['label'],worst_gain_pct=float(gain.min()),mean_gain_pct=float(gain.mean()),mape_range=[float(risks[:,2].min()),float(risks[:,2].max())],
                         maximum_metric_regression_pct=float(changes.max()),all_models_positive=bool(gain.min()>0)))
    rows.sort(key=lambda r:-r['worst_gain_pct']);write(root/'ROBUST_COMPARISON.json',dict(ranking=rows,selected=next((r for r in rows if r['worst_gain_pct']>.3 and r['maximum_metric_regression_pct']<1.5),None),official_result=None))
    print(json.dumps(rows[:8]),flush=True)
if __name__=='__main__':main()
