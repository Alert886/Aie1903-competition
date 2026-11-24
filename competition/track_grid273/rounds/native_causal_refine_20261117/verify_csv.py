from pathlib import Path
import csv,json,datetime,hashlib
import numpy as np

P=Path(__file__).resolve().parent
payload=json.loads((P/'exports/payload.json').read_text())
file=P/'exports'/payload['filename']
with file.open(encoding='utf8',newline='') as f:rows=list(csv.reader(f))
assert len(rows)==290 and all(len(row)==274 for row in rows)
assert rows[0]==payload['rows'][0]
timestamps=[r[0] for r in rows[1:]]
assert timestamps==[r[0] for r in payload['rows'][1:]] and len(set(timestamps))==289
ts=[datetime.datetime.fromisoformat(t) for t in timestamps]
assert all(b-a==datetime.timedelta(minutes=5) for a,b in zip(ts,ts[1:]))
actual=np.array([r[1:] for r in rows[1:]],float)
expected=np.load(P/'selected_predictions.npz')['prediction_1728']
assert np.array_equal(actual,expected) and np.isfinite(actual).all() and (actual>=0).all()
proof={'status':'passed','rows':289,'columns':274,'forecast_values':78897,'timestamps_exact_unique_5min':True,
       'exact_frozen_prediction_float_roundtrip':True,'finite_nonnegative':True,
       'first_timestamp':timestamps[0],'last_timestamp':timestamps[-1],
       'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
       'performance_scope':'Historical development gate only, one active evaluation day; not official performance acceptance.'}
(P/'csv_verification.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof,indent=2))
