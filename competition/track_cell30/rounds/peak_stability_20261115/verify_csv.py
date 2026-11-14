import csv,json
import numpy as np
import pandas as pd
from common import P,OLD,load
from replay_final import NAME,FILENAME


def main():
    ref=json.loads((OLD/'inputs/official_reference.json').read_text(encoding='utf8'))
    path=P/'exports'/FILENAME
    with path.open(encoding='utf8',newline='') as f:rows=list(csv.reader(f))
    assert len(rows)==290 and all(len(r)==31 for r in rows) and rows[0]==ref['columns']
    times=[r[0] for r in rows[1:]];assert times==ref['timestamps'] and len(set(times))==289
    ts=pd.to_datetime(times);assert ((ts[1:]-ts[:-1]).total_seconds()==300).all()
    values=np.array([r[1:] for r in rows[1:]],float);target=np.load(P/'ensemble_predictions.npz')[f'{NAME}_1728']
    assert np.isfinite(values).all() and (values>0).all();np.testing.assert_array_equal(values,target)
    _,bank,_,anchor,_=load();prev=anchor['balanced_event_calibration_1728'];b=bank['latest_1728'];assert np.any(abs(values-prev)>1e-6)
    result={'status':'passed','filename':FILENAME,'rows':289,'columns':31,'first_time':times[0],'last_time':times[-1],
            'numeric_roundtrip_max_abs':float(np.max(abs(values-target))),
            'max_relative_change_vs_previous':float(np.max(abs(values/prev-1))),
            'max_relative_change_vs_parent':float(np.max(abs(values/b-1))),
            'changed_points_vs_previous':int(np.sum(abs(values-prev)>1e-6)),
            'schema':'Exact template, no score estimates, comments, flags or extra rows/columns.'}
    (P/'csv_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
