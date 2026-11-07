"""Audit every predeclared profile on the previously explored retrospective window."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import sha,write
from r70_joint_guards_gpu import directions
from evaluate_grid_hazard_peak import build_options,scored,accepted

def main():
    p=argparse.ArgumentParser()
    for name in ('data','reference','training','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    frozen=json.loads((args.output/'frozen_selection.json').read_text())
    o=1439
    truth=pd.read_csv(args.data/'grid_train.csv').iloc[o:o+289,1:].to_numpy(float)
    base=np.load(args.reference/f'prediction_{o}.npy',allow_pickle=False)
    pool,_=build_options(args.training,o,base)
    x=directions(base,base,{n:pool[n] for n in frozen['options']})
    rows=[]
    for row in frozen['profiles']:
        forecast=np.maximum(base+(frozen['damping']*x@np.array(row['weights'])).reshape(base.shape),1.)
        score=scored(truth,forecast,base)
        rows.append(dict(profile=row['profile'],development_eligible=row['eligible'],
                         development_worst_mean_gain=row['worst_window'],score=score,
                         retrospective_eligible=accepted(score)))
    write(args.output/'retrospective_all_profiles.json',dict(retrospective_previously_explored=True,
          used_for_triage=True,frozen_selection_sha256=sha(args.output/'frozen_selection.json'),profiles=rows))
    print(json.dumps(rows,default=float),flush=True)

if __name__=='__main__':
    main()
