"""Reload all constituent models; same fixed five-member rule at every origin."""
import json
import numpy as np
import lightgbm as lgb
from common import P,PREV,OLD,OS,H,features,load
from shape_event import inputs as shape_inputs
from deploy import predict,replay as previous_replay
NAME='expanded_equal5'
FILENAME='cell30_CLOCK_COST_EQUAL5_RESEARCH_20261115.csv'
MEMBERS=['previous','gap_weighted_event','daily_clock_event','daily_clock_gap_weighted','daily_forecast_shape_event']


def probability(member,o,bank,y,r65):
    if member=='gap_weighted_event':
        x=features(o,bank,y,r65);path=P/f'cost_models/{member}_{o}.txt'
    elif member=='daily_clock_gap_weighted':
        x=shape_inputs(o,bank,y,r65,'daily_clock_event');path=P/f'clock_cost_models/{o}.txt'
    else:
        x=shape_inputs(o,bank,y,r65,member);path=P/f'shape_models/{member}_{o}.txt'
    model=lgb.Booster(model_str=path.read_text(encoding='utf8'))
    return model.predict(x.reshape(-1,x.shape[-1]),num_threads=4).reshape(H,30)


def replay(y=None,bank=None,r65=None,anchor=None,raw=None):
    if y is None:y,bank,r65,anchor,raw=load()
    member_raw={'previous':{k:v.copy() for k,v in raw.items()}}
    for member in MEMBERS[1:]:
        data={k:v.copy() for k,v in raw.items()}
        for o in OS:
            if o!=336:data[str(o)]=probability(member,o,bank,y[:o-290],r65)
        member_raw[member]=data
    preds={}
    for o in OS:
        parts=[predict(o,bank,y[:o-290],member_raw[member]) for member in MEMBERS]
        np.testing.assert_allclose(parts[0],anchor[f'balanced_event_calibration_{o}'],rtol=0,atol=1e-7)
        preds[f'{NAME}_{o}']=np.mean(parts,axis=0)
    return preds,member_raw


def main():
    y,bank,r65,anchor,raw=load()
    # Also reconstruct the predecessor from its saved event models, not only cached outputs.
    reproduced_anchor,reproduced_raw=previous_replay()
    for k,v in reproduced_anchor.items():np.testing.assert_allclose(v,anchor[k],rtol=0,atol=1e-7)
    for k,v in reproduced_raw.items():np.testing.assert_allclose(v,raw[k],rtol=0,atol=1e-7)
    preds,_=replay(y,bank,r65,reproduced_anchor,reproduced_raw);saved=np.load(P/'ensemble_predictions.npz')
    for k,v in preds.items():np.testing.assert_allclose(v,saved[k],rtol=0,atol=1e-7)
    ref=json.loads((OLD/'inputs/official_reference.json').read_text(encoding='utf8'))
    rows=[ref['columns']]+[[t,*v.tolist()] for t,v in zip(ref['timestamps'],preds[f'{NAME}_1728'])]
    assert len(rows)==290 and all(len(row)==31 for row in rows)
    folder=P/'exports';folder.mkdir(exist_ok=True)
    (folder/'payload.json').write_text(json.dumps({'filename':FILENAME,'rows':rows},ensure_ascii=False),encoding='utf8')
    print('Full saved-model replay matched; export payload prepared')


if __name__=='__main__':main()
