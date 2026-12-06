import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROAD=HERE.parent
ROOT=ROAD.parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def main():
    if (HERE/'input_receipt.json').exists():raise FileExistsError('Prepared already')
    grid_path=ROOT/'round66_grid273_sunday_protocol_20261104/weekday_train.csv'
    grid=pd.read_csv(grid_path,index_col=0,nrows=860)
    assert grid.shape==(860,273) and grid.columns.is_unique
    dates=pd.to_datetime(grid.index);assert (dates.dayofweek<5).all() and dates.is_unique
    g=grid.to_numpy(float);assert np.isfinite(g).all() and (g>=0).all()
    (HERE/'inputs').mkdir(exist_ok=True)
    receipts={}
    for o in (861,1150):
        old=ROAD/'batch33/inputs'/f'{o}.npz'
        with np.load(old,allow_pickle=False) as f:
            h=f['history'].copy();t=f['timestamps'].copy();future=f['future_timestamps'].copy();cols=f['columns'].copy()
        n=o-290;assert h.shape==(n,217)
        np.testing.assert_array_equal(dates[:n].to_numpy(dtype='datetime64[ns]'),pd.to_datetime(t).to_numpy(dtype='datetime64[ns]'))
        new=np.c_[h[:,:30],g[:n]];assert new.shape==(n,303)
        np.testing.assert_array_equal(new[:,:30],h[:,:30])
        duplicate=int(np.any(np.all(g[:n,:,None]==h[:,None,:],axis=0),axis=1).sum())
        distinct=len({sha256 for sha256 in (hashlib.sha256(np.ascontiguousarray(g[:n,j]).tobytes()).hexdigest() for j in range(273))})
        assert duplicate==0 and distinct==273
        dst=HERE/'inputs'/f'{o}.npz'
        np.savez_compressed(dst,history=new,timestamps=t,future_timestamps=future,columns=np.r_[cols[:30].astype(str),grid.columns.astype(str)])
        record={'origin':o,'input_sha256':sha(dst),'plan_sha256':sha(HERE/'PREDECLARED.json'),
            'shape':list(new.shape),'source_cell_packet_sha256':sha(old),'grid_weekday_file_sha256':sha(grid_path),
            'max_observation_original':o-1,'future_truth_present':False,'no_new_sunday_access':True,
            'exact_timestamp_alignment':True,'grid_columns_equal_existing217':duplicate,'distinct_grid_columns':distinct,
            'grid_source_rows_parsed':860,'actual_grid_rows_in_this_input':n}
        write(dst.with_suffix('.json'),record);receipts[str(o)]=record
    core=ROAD/'batch33/run_remote.py';(HERE/'frozen_core33.py').write_bytes(core.read_bytes())
    (HERE/'source_reference.json').write_bytes((ROAD/'batch33/source_reference.json').read_bytes())
    write(HERE/'CORE_REUSE.json',{'source':'../batch33/run_remote.py','source_sha256':sha(core),'infer_function_unchanged':True})
    write(HERE/'input_receipt.json',receipts)
    print('Prepared two303series weekday-only spatial packets; no futureGrid/Cell truth.')
if __name__=='__main__':main()
