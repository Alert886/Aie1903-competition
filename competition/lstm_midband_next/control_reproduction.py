"""Evaluation-only comparison of randomly re-trained controls, DEV only."""
import numpy as np
from midband import ROOT,write_json,sha,Data,metrics
data=Data()
rows=[]
for head,old in [('point','point_peer_direct'),('mq','mq_peer_season'),('normal','normal_peer_season')]:
    for origin in [720,864,1008]:
        for steps in [100,250,500,1000]:
            new=ROOT/f'runs/models/{head}_control/seed42/{origin}/prediction{steps:04}.npy'
            previous=ROOT.parent/f'lstm_accuracy_next/runs/models/{old}/seed42/{origin}/prediction{steps:04}.npy'
            if not new.exists():continue
            a=np.load(new);b=np.load(previous)
            strict=bool(np.allclose(a,b,rtol=2e-6,atol=.1))
            scores_a=metrics(data.values[origin:origin+289],a);scores_b=metrics(data.values[origin:origin+289],b)
            rows.append({'head':head,'origin':origin,'step':steps,'maximum_absolute_difference':float(abs(a-b).max()),
                'maximum_relative_difference':float(np.max(abs(a-b)/np.maximum(abs(b),1))),
                'strict_prediction_repeat_tolerance_passed':strict,
                'metric_relative_changes_percent':{k:100*(scores_a[k]/scores_b[k]-1) for k in ['MAE','RMSE','MAPE','M3','M6']},
                'new_sha256':sha(new),'previous_sha256':sha(previous),'equal_bytes':sha(new)==sha(previous)})
write_json(ROOT/'runs/control_reproduction.json',rows)
print('Compared',len(rows),'development controls, exact byte matches',sum(r['equal_bytes'] for r in rows),
      'strict tolerance matches',sum(r['strict_prediction_repeat_tolerance_passed'] for r in rows),
      'max metric drift percent',max(abs(v) for r in rows for v in r['metric_relative_changes_percent'].values()))
