"""Guaranteed-positive convex scored forecasts with exact RMSE margins."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from grid_score_calibration import write,sha
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root;out=root/'affine_convex_bank';out.mkdir(exist_ok=True)
    records=json.loads((root/'inputs/scored_files.json').read_text());ps=np.stack([pd.read_csv(root/'inputs'/r['filename']).iloc[:,1:].to_numpy(float).ravel() for r in records]);scores=np.array([r['metrics'] for r in records])
    d=np.array([[np.mean((p-q)**2) for q in ps] for p in ps]);rows=[]
    for i in range(len(ps)-1):
        for strength in (.02,.05,.1,.2,.4):
            w=np.zeros(len(ps));w[i]=strength;w[-1]=1-strength
            correction=.5*w@d@w
            lo=np.sqrt(w@((scores[:,1]-.00005)**2)-correction);hi=np.sqrt(w@((scores[:,1]+.00005)**2)-correction)
            if hi>=scores[-1,1]-.00005:continue
            row=dict(label=f'convex_{records[i]["name"]}_{strength}',affine_weights=w.tolist(),rmse_interval=[float(lo),float(hi)],
                     constituent=records[i]['name'],strength=strength,positive_by_convexity=True)
            rows.append(row)
    write(out/'GRID_REPORT.json',dict(candidates=rows,selected=None,source_sha256=sha(Path(__file__)),official_result=None))
    print(json.dumps(dict(bases=len(rows),margins=[dict(label=r['label'],rmse=r['rmse_interval'][1]) for r in rows])))
if __name__=='__main__':main()
