"""Identify duplicates and clock offset using the first visible weekday only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CELL=ROOT/"round41_cell30_sunday_holdout_20261103/weekday_train.csv"
AUX=HERE.parent/"weekend_transfer_20261111/inputs/cell_217_train.csv"


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def main():
    output=HERE/"source_preflight.json"
    if output.exists():raise FileExistsError(output)
    cell=pd.read_csv(CELL,index_col=0,nrows=288)
    # Header is line0. Skip data rows0..289 BEFORE parsing their values.
    auxiliary=pd.read_csv(AUX,index_col=0,skiprows=range(1,291),nrows=288)
    assert cell.shape==(288,30) and auxiliary.shape==(288,217)
    dates=pd.to_datetime(cell.index).as_unit("ns")
    other_dates=pd.to_datetime(auxiliary.index).as_unit("ns")
    offset=dates.asi8-other_dates.asi8
    assert np.all(offset==50*60*10**9)
    assert not (dates.dayofweek>=5).any() and np.all(np.diff(dates.asi8)==300*10**9)
    target=cell.to_numpy(float);pool=auxiliary.to_numpy(float)
    assert np.isfinite(target).all() and np.isfinite(pool).all() and (pool>=0).all()
    matches=[];differences=[]
    for i in range(30):
        distance=np.max(abs(pool-target[:,i,None]),axis=0)
        candidates=np.flatnonzero(distance<=1.)
        assert len(candidates)==1,(i,candidates.tolist())
        matches.append(int(candidates[0]));differences.append(float(distance[candidates[0]]))
    assert len(set(matches))==30
    remaining=[i for i in range(217) if i not in set(matches)]
    write(output,{"mapping_fit_weekday_rows":288,"latest_observation":str(dates[-1]),
        "cell_weekday_sha256":sha(CELL),"auxiliary_raw_sha256":sha(AUX),
        "auxiliary_timestamp_shift_minutes":50,"initial_raw_rows_skipped_before_parse":290,
        "cell30_to_aux217":matches,"max_absolute_mapping_differences":differences,
        "additional_series":len(remaining),"remaining_aux_indices":remaining,
        "target_columns":cell.columns.tolist(),"aux_columns":auxiliary.columns.tolist(),
        "source_sha256":sha(Path(__file__)),"new_independent_dates":0,"sunday_observations_parsed":0})
    print({"mapping":matches,"max_difference":max(differences),"extra_series":len(remaining),"offset_minutes":50},flush=True)


if __name__=="__main__":main()
