"""New target: another 0.5% against each delivered Round05 primary."""
from common import *

ORIGINS=[576,720,864,1008,1152,1439,1728]
OUT=RUN/'round06_20261101'
REFERENCE=RUN/'round05_20261101/selected/primary'

def baseline(o):return np.load(REFERENCE/f'prediction_{o}.npy')

def register():
    obj=dict(track=TRACK,goal_relative_percent=.5,reference=str(REFERENCE.relative_to(ROOT)),
        reference_hashes={str(o):sha(REFERENCE/f'prediction_{o}.npy') for o in ORIGINS},data=Data().fingerprint,
        requirement='4/5 metric means, >3/6 origins, worst fold-metric regression <=2%',
        exposed_history=True,official_submission=False)
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==obj
    else:write(path,obj)

def result(predictions):
    d=Data();c=compare([evaluate(d,o,predictions[o]) for o in ORIGINS[:-1]],
        [evaluate(d,o,baseline(o)) for o in ORIGINS[:-1]])
    return dict(comparison=c,qualifies=qualifies(c,6),goal_05=qualifies(c,6) and c['gain_percent']>=.5)

def save(name,predictions,**metadata):
    folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in predictions.items():
        assert p.shape==(289,CELLS) and np.isfinite(p).all() and (p>=0).all()
        np.save(folder/f'prediction_{o}.npy',p)
    row=dict(name=name,**result(predictions),**metadata);write(folder/'result.json',row)
    print('ROUND06',TRACK,name,row['comparison'],flush=True);return row
