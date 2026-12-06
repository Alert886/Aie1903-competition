"""Reload the fixed pure model; never train implicitly."""
import argparse,time
import numpy as np
import pandas as pd
from refine import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--seed',type=int,choices=[42,1903,2026],default=42);p.add_argument('--out',required=True);a=p.parse_args()
    out=Path(a.out).resolve();assert not out.exists(),'Refusing to replace existing output'
    row=read_json(ROOT/'runs/frozen.json')['selected'][0];path=ROOT/f'runs/models/{row["config"]["name"]}/seed{a.seed}/1728/step{row["steps"]:04}.pt'
    start=time.perf_counter();model,bank=load(path,1728,a.device);pred=infer(model,bank)
    expected=np.load(path.with_name(f'prediction{row["steps"]:04}.npy'));np.testing.assert_allclose(pred,expected,rtol=3e-4,atol=1.)
    data=Data();frame=pd.DataFrame(pred,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:].astype(str))
    assert frame.shape==(289,218) and np.isfinite(pred).all() and (pred>=0).all();out.parent.mkdir(parents=True,exist_ok=True);frame.to_csv(out,index=False)
    write_json(out.with_suffix('.json'),{'name':row['name'],'seed':a.seed,'device':a.device,'maximum_absolute_difference':float(abs(pred-expected).max()),'cold_seconds':time.perf_counter()-start,'pure_raw_data_only':True});print(out)

if __name__=='__main__':main()
