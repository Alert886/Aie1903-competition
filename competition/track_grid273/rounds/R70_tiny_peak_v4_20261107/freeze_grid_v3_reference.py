"""Rebuild the frozen V3 strategy's historical predictions for a fair comparison."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import HORIZON,sha,write
from r70_joint_guards_gpu import directions
from evaluate_grid_lora_v2 import bank

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','reference','grouped','univariate','selection','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    freeze=json.loads((args.selection/'frozen_selection.json').read_text())
    args.output.mkdir(parents=True)
    result={}
    for o in (861,1150,1439,1728):
        base=np.load(args.reference/f'prediction_{o}.npy',allow_pickle=False)
        pool,_=bank(args,o,base)
        pool={n:pool[n] for n in freeze['options']}
        forecast=np.maximum(base+(freeze['damping']*directions(base,base,pool)@np.array(freeze['selected']['weights'])).reshape(base.shape),1.)
        saved=args.selection/f'prediction_{o}.npy'
        if saved.exists():
            np.testing.assert_array_equal(forecast,np.load(saved,allow_pickle=False))
        path=args.output/f'prediction_{o}.npy'
        np.save(path,forecast)
        result[str(o)]=dict(prediction_sha256=sha(path),selection_sha256=sha(args.selection/'frozen_selection.json'))
    csv=args.selection/'grid273_CHRONOS_LORA_V3.csv'
    assert sha(csv)=='eb9f81b2be0f607d738cdc7c42163441358b3b71745b9cb5e44287d64fb5b170'
    np.testing.assert_allclose(pd.read_csv(csv).iloc[:,1:],forecast,rtol=1e-14,atol=1e-8)
    write(args.output/'manifest.json',dict(predictions=result,formal_csv_sha256=sha(csv),
         retrospective_previously_explored=True,source_sha256=sha(Path(__file__))))
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    main()
