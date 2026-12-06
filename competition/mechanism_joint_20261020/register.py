from pathlib import Path
import time
import common as c
c.write(c.ROOT/'protocol.json',dict(created_unix=time.time(),development=c.DEV,confirmation=c.CONF,
 methods=['joint'],directions=['complement','local_iqr_huber','uniform_boost'],fit_count=12,
 rationale='Individually constrained directions can fail while cancelling different metric regressions in combination. This is one fixed finite joint test, not a new architecture.',
 bounds='Three nonnegative coefficients sum<=1, calibration+/-0.005. Each direction clipped+/-0.5g; final predictions stay nonnegative.',
 objective='DEV15current mean ratios+.001sum(alpha^2)+.01cal^2;6protectedsubsets;2%foldmetric cap',
 control='Uniform boost plus calibration, same six subsets. Main must beat eligible control.',
 selection='At most1;5means first then DEVgain rounded7 descending;4mean/majority/2%gate. No new CONF scores yet.',
 adaptive=True,history='Registered after three individual branches failed DEV. All known windows are exploratory, not blind.',data=c.ev.Data().fingerprint))
inputs={}
for folder in ['subspace_reliability_20261020','complementary_groups_20261020','fusion_huber_decision_20261020']:
 for name in ['protocol.json','source_registration.json','runs/frozen.json']:
  p=c.P/folder/name;inputs[p.relative_to(c.P).as_posix()]=c.sha(p)
for o in c.DEV:
 g,d=c.design(o,'joint')
 p=c.P/f'fusion_huber_decision_20261020/runs/directions/local_iqr_huber/{o}.npy';inputs[p.relative_to(c.P).as_posix()]=c.sha(p)
 for method in c.comp.NATIVE_METHODS:
  p=c.P/f'complementary_groups_20261020/runs/native/{method}/{o}.npy';inputs[p.relative_to(c.P).as_posix()]=c.sha(p)
paths=[c.ROOT/n for n in ['common.py','register.py','fit.py']]+[c.comp.ROOT/'common.py',c.boost.ROOT/'common.py',c.ev.R/'evaluation.py',c.ev.R/'baseline_registration.json']
c.write(c.ROOT/'source_registration.json',dict(protocol_sha256=c.sha(c.ROOT/'protocol.json'),sources={p.relative_to(c.P).as_posix():c.sha(p) for p in paths},inputs=inputs))
print('JOINT_REGISTERED',c.sha(c.ROOT/'protocol.json'))
