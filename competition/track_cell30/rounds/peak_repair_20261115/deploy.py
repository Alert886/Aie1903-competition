"""Replay the frozen final recipe from saved models and causal prefix features."""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit
from asymmetric import P,OLD,OS,H,masses,middle
from risk_veto import features
from event_calibration import calibrate as frequency_calibrate
from severity_calibration import calibrate as severity_calibrate


def event_outputs(o,bank,y,r65):
    b=bank[f'latest_{o}'];q=bank[f'quantiles_{o}']
    m,_=masses(o,bank,y,'group');mu=(m*q).sum(0);mask=q>=3e6;prob=(m*mask).sum(0)
    if o==336:return {str(o):prob}
    body=np.divide((m*q*~mask).sum(0),1-prob,out=b.copy(),where=1-prob>1e-8)
    x=features(o,bank,y,r65).reshape(H*30,-1)
    clf=lgb.Booster(model_str=(P/f'event_models/{o}_classifier.txt').read_text(encoding='utf8'))
    tail=lgb.Booster(model_str=(P/f'event_models/{o}_tail.txt').read_text(encoding='utf8'))
    return {str(o):clf.predict(x,num_threads=4).reshape(H,30),f'body_{o}':body,
            f'native_probability_{o}':prob,f'native_mean_{o}':mu,
            f'tail_prediction_{o}':np.maximum(tail.predict(x,num_threads=4).reshape(H,30)*1e6,3e6)}


def predict(o,bank,y,raw):
    anchor=middle(o,bank,y)
    if o==336:return anchor
    b=bank[f'latest_{o}'];gate=expit(np.log(np.maximum(b,1)/1e6)/.35)**2
    pp=[]
    for calibrator in (frequency_calibrate,severity_calibrate):
        pi,info=calibrator(o,raw,y)
        if info.get('fitted'):assert info['max_target']<o
        mu=(1-pi)*raw[f'body_{o}']+pi*raw[f'tail_prediction_{o}']
        pp.append(anchor+.25*gate*np.clip(mu-raw[f'native_mean_{o}'],-.2*b,.2*b))
    return .5*pp[0]+.5*pp[1]


def replay():
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float)
    bank=dict(np.load(OLD/'inputs/parent_native.npz'))
    saved=np.load(P/'r65_pure_inputs.npz');r65={o:saved[str(o)] for o in OS}
    raw={};preds={}
    for o in OS:
        raw.update(event_outputs(o,bank,y[:o-290],r65))
        preds[f'balanced_event_calibration_{o}']=predict(o,bank,y[:o-290],raw)
    return preds,raw


def main():
    preds,_=replay()
    expected=np.load(P/'final_candidate_predictions.npz')
    for k,v in preds.items():np.testing.assert_allclose(v,expected[k],rtol=0,atol=1e-7)
    ref=json.loads((OLD/'inputs/official_reference.json').read_text(encoding='utf8'))
    values=preds['balanced_event_calibration_1728']
    rows=[ref['columns']]+[[t,*v.tolist()] for t,v in zip(ref['timestamps'],values)]
    assert len(rows)==290 and all(len(r)==31 for r in rows)
    folder=P/'exports';folder.mkdir(exist_ok=True)
    payload={'filename':'cell30_BALANCED_PEAK_EVENT_RESEARCH_20261115.csv','rows':rows}
    (folder/'payload.json').write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
    print(json.dumps({'replay':'matches_frozen_candidate','shape':list(values.shape),'first_time':rows[1][0],'last_time':rows[-1][0]}))


if __name__=='__main__':main()
