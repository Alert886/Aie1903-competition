"""New-layer causal input checks and saved risk-model replay, not a blind test."""
import json,sys
import numpy as np
import pandas as pd
import scipy
import lightgbm as lgb
from asymmetric import P,OLD,OS,EVAL,middle
from tail_mean import tail_excess
from context_gate import context
from constrained_stack import directions
from risk_veto import features
from deploy import replay as replay_final,event_outputs,predict
from event_calibration import calibrate as frequency_calibrate
from severity_calibration import calibrate as severity_calibrate


def main():
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));raw=np.load(P/'r65_pure_inputs.npz');r65={o:raw[str(o)] for o in OS};rng=np.random.default_rng(1903);out={}
    for o in EVAL:
        altered=y.copy();altered[o-290:]=rng.uniform(1,1e9,altered[o-290:].shape)
        b2={k:v.copy() for k,v in bank.items()};r2={k:v.copy() for k,v in r65.items()}
        for k in b2:
            if k!='levels' and int(k.rsplit('_',1)[1])>o:b2[k]=rng.uniform(1,1e8,b2[k].shape)
        for s in r2:
            if s>o:r2[s]=rng.uniform(1,1e8,r2[s].shape)
        # Full changed arrays enter the functions; equality is not produced by pre-slicing the test input.
        for a,b in [(middle(o,bank,y),middle(o,b2,altered)),(tail_excess(o,bank,y)[0],tail_excess(o,b2,altered)[0]),(context(o,bank,y,'past_bias_flow'),context(o,b2,altered,'past_bias_flow')),(directions(o,bank,y,r65,'signed_peak'),directions(o,b2,altered,r2,'signed_peak')),(features(o,bank,y,r65),features(o,b2,altered,r2))]:assert np.array_equal(a,b)
        out[str(o)]={'actual_future_values_mutated':True,'new_middle_tail_context_stack_risk_inputs_invariant':True}
    saved=np.load(P/'predicted_risk.npz');replay={}
    for o in EVAL+[1728]:
        x=features(o,bank,y[:o-290],r65);pp=[]
        for j in range(5):
            model=lgb.Booster(model_str=(P/f'risk_models/{o}_risk{j}.txt').read_text(encoding='utf8'))
            pp.append(model.predict(x.reshape(-1,x.shape[-1])))
        p=np.stack(pp,-1).reshape(289,30,5);np.testing.assert_allclose(p,saved[str(o)],rtol=1e-12,atol=1e-12);replay[str(o)]=float(np.max(abs(p-saved[str(o)])))
    final,raw_event=replay_final();stored_event=dict(np.load(P/'peak_event_probability.npz'));stored_final=np.load(P/'final_candidate_predictions.npz');event_replay={}
    for k,v in raw_event.items():np.testing.assert_allclose(v,stored_event[k],rtol=0,atol=1e-7)
    for k,v in final.items():
        np.testing.assert_allclose(v,stored_final[k],rtol=0,atol=1e-7)
        event_replay[k]=float(np.max(abs(v-stored_final[k])))
    for o in EVAL:
        altered=y.copy();altered[o-290:]=rng.uniform(1,1e9,altered[o-290:].shape)
        b2={k:v.copy() for k,v in bank.items()};r2={k:v.copy() for k,v in r65.items()};e2={k:v.copy() for k,v in raw_event.items()}
        for k in b2:
            if k!='levels' and int(k.rsplit('_',1)[-1])>o:b2[k]=rng.uniform(1,1e8,b2[k].shape)
        for s in r2:
            if s>o:r2[s]=rng.uniform(1,1e8,r2[s].shape)
        for k in e2:
            if int(k.rsplit('_',1)[-1])>o:e2[k]=rng.uniform(0,1e8,e2[k].shape)
        changed=event_outputs(o,b2,altered,r2)
        for k,v in changed.items():np.testing.assert_array_equal(v,raw_event[k])
        for fn in [frequency_calibrate,severity_calibrate]:
            np.testing.assert_array_equal(fn(o,e2,altered)[0],fn(o,raw_event,y)[0])
        np.testing.assert_allclose(predict(o,b2,altered,e2),final[f'balanced_event_calibration_{o}'],rtol=0,atol=1e-7)
        out[str(o)]['event_models_calibrations_and_final_prediction_invariant']=True
    performance=json.loads((P/'final_candidate_results.json').read_text())['candidates']['balanced_event_calibration']['pooled']
    assert performance['all_five_positive'] and performance['preserves_four_middle_gains']
    stems=['asymmetric','tail_mean','context_gate','expert_peak','constrained_stack','shrunk_cell_bias','risk_veto','peak_event','event_calibration','calibration_shrink','severity_calibration','final_candidate']
    for stem in stems:
        preds=np.load(P/f'{stem}_predictions.npz');meta=json.loads((P/f'{stem}_results.json').read_text())
        for key in preds:
            o=int(key.rsplit('_',1)[1]);v=preds[key];assert v.shape==(289,30) and np.isfinite(v).all() and (v>0).all()
            b=bank[f'latest_{o}'];assert np.max(abs(v/b-1))<.1500001
        for key,info in meta.get('fits',{}).items():
            o=int(key.rsplit('_',1)[-1])
            if 'max_training_target' in info:assert info['max_training_target']<o
            if 'max_target' in info:assert info['max_target']<o
    result={'status':'passed_new_layer_checks','boundary_checks':out,'saved_model_replay_max_abs':replay,'prediction_shape_finite_positive_bounded':True,
            'saved_event_and_final_pipeline_replay_max_abs':event_replay,'historical_pooled_acceptance':performance,
            'runtime':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'lightgbm':lgb.__version__},
            'scope':'Checks do not assert performance, independent validation, or removal of legacy Sunday/selection exposure. Formal1728 has no available future targets; only historical mutation tests are nontrivial.'}
    (P/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
