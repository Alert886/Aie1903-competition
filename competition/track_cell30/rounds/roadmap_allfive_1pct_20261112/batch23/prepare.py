"""Only observed weekday prefixes are sent to the existing GPU environment."""
import argparse,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch01'))
from common import *
import pandas as pd

OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--origins',nargs='+',type=int,default=[861,1150]);args=parser.parse_args()
    assert set(args.origins).issubset({861,1150,1439})
    if 1439 in args.origins:assert read(OUT/'selection.json')['eligible_before1439']
    path=ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert sha(path)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(path,index_col=0,nrows=max(args.origins)-290);times=pd.to_datetime(frame.index)
    assert not (times.dayofweek>=5).any() and (np.diff(times.asi8)==300*10**9).all()
    for o in args.origins:
        dest=OUT/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        n=o-290;history=frame.iloc[:n].to_numpy(float);observed=times[:n].asi8;future=observed[-1]+np.arange(1,290)*300*10**9
        assert history.shape==(n,30) and np.isfinite(history).all() and history.min()>0
        dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,history=history,timestamps=observed,future_timestamps=future,columns=frame.columns.to_numpy(str))
        write(dest.with_suffix('.json'),{'origin':o,'history_rows':n,'maximum_observation_original':o-1,
            'evaluation_future_truth_present':False,'past_labels_present_for_training':True,'new_sunday_access':False,
            'input_sha256':sha(dest),'plan_sha256':sha(OUT/'PREDECLARED.json'),'prepare_source_sha256':sha(Path(__file__))})
    reference=ROOT/'track_cell30/rounds/cisco_forecast_residual_20261111/trained/source_identity.json'
    (OUT/'source_reference.json').write_bytes(reference.read_bytes())
    print('Packed only weekdayprefixes',args.origins,'no evaluationfuture labels orSunday.')

if __name__=='__main__':main()
