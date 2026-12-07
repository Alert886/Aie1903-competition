"""Freeze the officially scored V5 recipe for aligned R8 experiments."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import sha,write
from r70_joint_guards_gpu import directions
from evaluate_grid_hazard_peak import build_options

def main():
    p=argparse.ArgumentParser()
    for n in ('reference','training','selection','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();f=json.loads((a.selection/'frozen_selection.json').read_text());a.output.mkdir(parents=True)
    result={}
    for o in (861,1150,1439,1728):
        b=np.load(a.reference/f'prediction_{o}.npy',allow_pickle=False);pool,_=build_options(a.training,o,b)
        forecast=np.maximum(b+(f['damping']*directions(b,b,{n:pool[n] for n in f['options']})@np.array(f['selected']['weights'])).reshape(b.shape),1.)
        old=a.selection/f'prediction_{o}.npy'
        if old.exists():np.testing.assert_array_equal(forecast,np.load(old,allow_pickle=False))
        path=a.output/f'prediction_{o}.npy';np.save(path,forecast)
        result[str(o)]=dict(prediction_sha256=sha(path),selection_sha256=sha(a.selection/'frozen_selection.json'))
    csv=a.selection/'grid273_COVERAGE_V5.csv'
    assert sha(csv)=='69e5e7b11171d3c59c991a4baf5e917552c3fe1a541908db1d8a4917698a824f'
    np.testing.assert_allclose(pd.read_csv(csv).iloc[:,1:],forecast,rtol=1e-14,atol=1e-8)
    write(a.output/'manifest.json',dict(predictions=result,formal_csv_sha256=sha(csv),source_sha256=sha(Path(__file__))))
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
