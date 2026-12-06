"""Validate the actual delivered bytes, including all grid and timestamp positions."""
import csv,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
payload=json.loads((P/'payload.json').read_text(encoding='utf8'))
with (P/payload['filename']).open(encoding='utf8',newline='') as f:rows=list(csv.reader(f))
assert len(rows)==290 and all(len(row)==274 for row in rows)
assert rows[0]==payload['rows'][0]
assert [r[0] for r in rows[1:]]==[r[0] for r in payload['rows'][1:]]
assert len(set(r[0] for r in rows[1:]))==289
a=np.array([r[1:] for r in rows[1:]],float)
b=np.load(P.parent/'protected_mask_predictions.npz')['expanded_protected_mask100k_1728']
assert np.array_equal(a,b) and np.isfinite(a).all() and (a>=0).all()
result={'status':'passed','rows':289,'columns':274,'timestamp_and_grid_order_match':True,
        'all_values_equal_frozen_prediction':True,'nonnegative_finite':True,
        'first_timestamp':rows[1][0],'last_timestamp':rows[-1][0],
        'minimum':float(a.min()),'maximum':float(a.max()),'csv_bytes':(P/payload['filename']).stat().st_size}
(P/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
