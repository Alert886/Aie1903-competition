import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).parent
plan=json.loads((root/'plan.json').read_text())
frames=[]
for record in plan['inputs']:
 p=root/'inputs'/record['filename']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256']
 frames.append(pd.read_csv(p))
ps=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);w=np.array(plan['weights']);assert abs(w.sum()-1)<1e-12
csv=root/'CELL30_20261108_SECOND_GUARDED.csv';assert hashlib.sha256(csv.read_bytes()).hexdigest()==plan['candidate_sha256']
frame=pd.read_csv(csv);assert frame.shape==(289,31)
assert all(f.columns.equals(frame.columns) and f.timestamp.equals(frame.timestamp) for f in frames)
p=frame.iloc[:,1:].to_numpy(float).ravel();np.testing.assert_allclose(w@ps,p,rtol=1e-13,atol=1e-7)
assert np.isfinite(p).all() and (p>=0).all()
scores=np.array([r['metrics'] for r in plan['inputs']]);d=np.array([[np.mean((a-b)**2) for b in ps] for a in ps]);c=.5*w@d@w
low=np.where(w>=0,scores[:,1]-.00005,scores[:,1]+.00005);high=np.where(w>=0,scores[:,1]+.00005,scores[:,1]-.00005)
interval=[np.sqrt(w@(low*low)-c),np.sqrt(w@(high*high)-c)];np.testing.assert_allclose(interval,plan['rmse_interval'],atol=1e-6,rtol=1e-13)
official=json.loads((root/'SECOND_OFFICIAL_FEEDBACK_20261108.json').read_text(encoding='utf-8'))
assert interval[0]<=official['metrics']['RMSE']<=interval[1]
print(json.dumps(dict(status='passed',candidate_sha256=plan['candidate_sha256'],rmse_interval=interval,official_rmse=official['metrics']['RMSE'])))
