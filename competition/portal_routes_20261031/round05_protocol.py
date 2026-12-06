"""Frozen delivered-candidate references for the next 0.5% historical target."""
from common import *

ORIGINS=[576,720,864,1008,1152,1439,1728]
OUT=RUN/'round05_20261101'
REFERENCE=RUN/('paired_decision_20261101' if TRACK=='cell30' else 'robust_lstm_bridge_20261101')

def baseline(o):return np.load(REFERENCE/f'prediction_{o}.npy')

def register():
    registration=dict(track=TRACK,goal_relative_percent=.5,reference=str(REFERENCE.relative_to(ROOT)),
        prediction_hashes={str(o):sha(REFERENCE/f'prediction_{o}.npy') for o in ORIGINS},
        metric_requirement='at least four mean metrics, more than half of origins; worst fold-metric regression <=2%',
        exposed_history=True,official_submission=False,data=Data().fingerprint)
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==registration
    else:write(path,registration)
    return registration

def result(predictions):
    d=Data();comparison=compare([evaluate(d,o,predictions[o]) for o in ORIGINS[:-1]],
                               [evaluate(d,o,baseline(o)) for o in ORIGINS[:-1]])
    return dict(comparison=comparison,qualifies=qualifies(comparison,6),
        goal_05=qualifies(comparison,6) and comparison['gain_percent']>=.5,
        reference=str(REFERENCE.relative_to(ROOT)),exposed_history=True)
