"""Check submission schema and exact correspondence to the frozen prediction."""
import csv,json
import numpy as np
import pandas as pd
from asymmetric import P,OLD


def main():
    ref=json.loads((OLD/'inputs/official_reference.json').read_text(encoding='utf8'))
    path=P/'exports/cell30_BALANCED_PEAK_EVENT_RESEARCH_20261115.csv'
    with path.open(encoding='utf8',newline='') as f:rows=list(csv.reader(f))
    assert rows[0]==ref['columns'] and len(rows)==290 and all(len(r)==31 for r in rows)
    times=[r[0] for r in rows[1:]];assert times==ref['timestamps'] and len(set(times))==289
    ts=pd.to_datetime(times);assert ((ts[1:]-ts[:-1]).total_seconds()==300).all()
    got=np.array([r[1:] for r in rows[1:]],dtype=float)
    expected=np.load(P/'final_candidate_predictions.npz')['balanced_event_calibration_1728']
    assert np.isfinite(got).all() and (got>0).all()
    np.testing.assert_allclose(got,expected,rtol=0,atol=1e-7)
    b=np.load(OLD/'inputs/parent_native.npz')['latest_1728']
    assert np.any(abs(got-b)>1e-6) and np.max(abs(got/b-1))<=.1000001
    result={'status':'passed','file':path.name,'rows':289,'columns':31,'first_time':times[0],'last_time':times[-1],
            'numeric_roundtrip_max_abs':float(np.max(abs(got-expected))),
            'formal_max_relative_change_vs_parent':float(np.max(abs(got/b-1))),
            'changed_points_vs_parent':int(np.sum(abs(got-b)>1e-6)),
            'schema':'exact original header and timestamps, 30 finite positive forecast columns; no metrics or notes'}
    (P/'csv_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
