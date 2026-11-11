"""Pack canonical217-series prefixes without parsing the initialSunday rows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import HERE,read,sha,write
from preflight import CELL,AUX

INITIAL=(288,571,576,860)


def load_prefix(n):
    source=read(HERE/"source_preflight.json")
    assert sha(CELL)==source["cell_weekday_sha256"] and sha(AUX)==source["auxiliary_raw_sha256"]
    target=pd.read_csv(CELL,index_col=0,nrows=n)
    auxiliary=pd.read_csv(AUX,index_col=0,skiprows=range(1,291),nrows=n)
    assert target.shape==(n,30) and auxiliary.shape==(n,217)
    assert target.columns.tolist()==source["target_columns"] and auxiliary.columns.tolist()==source["aux_columns"]
    dates=pd.to_datetime(target.index).as_unit("ns")
    other=pd.to_datetime(auxiliary.index).as_unit("ns")+pd.Timedelta(minutes=50)
    np.testing.assert_array_equal(dates.asi8,other.asi8)
    assert not (dates.dayofweek>=5).any() and np.all(np.diff(dates.asi8)==300*10**9)
    cell=target.to_numpy(float);pool=auxiliary.to_numpy(float)
    difference=np.max(abs(cell-pool[:,source["cell30_to_aux217"]]))
    assert difference<=1.
    raw=np.c_[cell,pool[:,source["remaining_aux_indices"]]]
    assert raw.shape==(n,217) and np.isfinite(raw).all() and (raw>=0).all()
    names=["target/"+str(c) for c in target.columns]+["aux/"+str(auxiliary.columns[i]) for i in source["remaining_aux_indices"]]
    return raw,dates,names,float(difference)


def prepare(n):
    if n not in INITIAL:
        assert n in (864,1149)
        import study
        lock=read(HERE/"selection.json")
        assert lock["identity"]==study.identity()
        *_,fit_ok,control_ok=study.fit_reports(lock)
        assert fit_ok and control_ok,"Block before diagnostic prefix parsing"
    path=HERE/"inputs"/f"{n}.npz"
    if path.exists():raise FileExistsError(path)
    raw,dates,names,difference=load_prefix(n)
    future=pd.date_range(dates[-1]+pd.Timedelta(minutes=5),periods=289,freq="5min")
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path,history=raw,timestamps=dates.asi8,future_timestamps=future.asi8,columns=np.array(names))
    write(path.with_suffix(".json"),{"origin_weekday":n,"max_label_weekday":n-1,"shape":list(raw.shape),
        "target_count":30,"additional_distinct_series":187,"mapping_fitted_through_weekday":287,
        "mapping_max_difference_on_visible_prefix":difference,"sunday_observations_parsed":0,
        "future_truth_present":False,"input_sha256":sha(path),"preflight_sha256":sha(HERE/"source_preflight.json"),
        "preparer_sha256":sha(Path(__file__)),"helper_sha256":sha(HERE/"common.py"),
        "plan_sha256":sha(HERE/"PLAN.json"),"first_timestamp":str(dates[0]),"last_timestamp":str(dates[-1])})
    print(n,raw.shape,"FIRST30_TARGET",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins",nargs="+",type=int,default=INITIAL)
    for origin in parser.parse_args().origins:prepare(origin)
