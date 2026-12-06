"""Materialize only the frozen critic's1439 context after bothFIT gates pass."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
spec=importlib.util.spec_from_file_location("frozen_signed_critic",PARENT/"study.py")
critic=importlib.util.module_from_spec(spec);spec.loader.exec_module(critic)
core=critic.core


def main():
    lock=core.read(PARENT/"selection.json")
    assert lock["identity"]==critic.identity()
    _,_,_,fit_ok,control_ok=critic.fit_reports(lock)
    assert fit_ok and control_ok,"Reject before anydiagnostic historyread"
    path=HERE/"inputs/1439.npz"
    if path.exists():raise FileExistsError(path)
    weekday=core.ROOT/"round41_cell30_sunday_holdout_20261103/weekday_train.csv"
    expected="6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae"
    assert core.sha(weekday)==expected
    prefix=pd.read_csv(weekday,index_col=0,nrows=1149)
    times=pd.to_datetime(prefix.index)
    assert prefix.shape==(1149,30) and not (times.dayofweek>=5).any()
    assert np.all(np.diff(times.asi8)==300*10**9)
    history=prefix.to_numpy(float)
    assert np.isfinite(history).all() and (history>=0).all()
    future=pd.date_range(times[-1]+pd.Timedelta(minutes=5),periods=289,freq="5min")
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path,history=history,timestamps=times.asi8,future_timestamps=future.asi8,
                        columns=np.array(prefix.columns,dtype=str))
    core.write(path.with_suffix(".json"),{"origin_original":1439,"origin_weekday":1149,
        "context_rows":1149,"context_first_weekday_row":0,"max_label_weekday":1148,
        "first_context_timestamp":str(times[0]),"last_context_timestamp":str(times[-1]),
        "first_future_timestamp":str(future[0]),"last_future_timestamp":str(future[-1]),
        "future_truth_present":False,"sunday_used":False,"input_sha256":core.sha(path),
        "source_sha256":core.sha(Path(__file__)),"weekday_sha256":expected,
        "plan_sha256":core.sha(PARENT/"PLAN.json"),"activation_selection_sha256":core.sha(PARENT/"selection.json"),
        "parent_recipe":"Trial13 fixedworker/config; activationbelongsTrial14,notfailedTrial13"})
    print("1439 inputpreparedafterfrozenFITgates",history.shape,flush=True)


if __name__=="__main__":main()
