import sys,hashlib,shutil
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch01'))
from common import ROOT,read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    path=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert sha(path)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(path,index_col=0);assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    for o in (336,625,861,1150):
        dest=HERE/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True);n=o-290;history=frame.iloc[:n].to_numpy(float)
        assert history.shape==(n,30) and np.isfinite(history).all()
        np.savez_compressed(dest,history=history,timestamps=pd.to_datetime(frame.index[:n]).as_unit('ns').asi8)
        write(dest.with_suffix('.json'),{'origin':o,'maximum_observation_original':o-1,'input_sha256':sha(dest),
            'weekday_source_sha256':sha(path),'plan_sha256':sha(HERE/'PREDECLARED.json'),
            'future_truth_present':False,'new_sunday_access':False})
    for name in ('frozen_core.py','source_reference.json'):shutil.copyfile(HERE.parent/'batch24'/name,HERE/name)
    print('Prepared four pure history-only packets; no future target or1439.')
if __name__=='__main__':main()
