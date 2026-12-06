"""Load a frozen pure-LSTM checkpoint and predict without retraining."""
import argparse,time
import numpy as np
import pandas as pd
import torch
from pure_lstm import ROOT,Data,load,infer,write_json,read_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--seed',type=int,choices=[42,1903,2026],default=42)
    p.add_argument('--origin',type=int,default=1728);p.add_argument('--out',required=True);a=p.parse_args()
    out=ROOT/a.out if not __import__('pathlib').Path(a.out).is_absolute() else __import__('pathlib').Path(a.out)
    assert not out.exists(),'Refusing to replace output';torch.set_num_threads(4)
    row=read_json(ROOT/'runs/frozen.json')['selected'][0];path=ROOT/f'runs/models/{row["config"]["name"]}/seed{a.seed}/{a.origin}/step{row["steps"]:04}.pt'
    start=time.perf_counter();model,bank=load(path,a.origin,a.device);pred=infer(model,bank)
    ref=np.load(path.with_name(f'prediction{row["steps"]:04}.npy'));np.testing.assert_allclose(pred,ref,rtol=3e-4,atol=1.)
    data=Data();frame=pd.DataFrame(pred,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[a.origin:a.origin+289].astype(str))
    assert frame.shape==(289,218) and np.isfinite(pred).all() and (pred>=0).all()
    out.parent.mkdir(parents=True,exist_ok=True);frame.to_csv(out,index=False)
    write_json(out.with_suffix('.json'),{'config':row['name'],'origin':a.origin,'seed':a.seed,'device':a.device,'maximum_absolute_difference':float(abs(pred-ref).max()),'cold_seconds':time.perf_counter()-start,'source':'Pure LSTM; competition raw data only; experimental, not a replacement for stronger fusion'})
    print(out)

if __name__=='__main__':main()
