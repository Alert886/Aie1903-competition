"""New feature/training boundaries, saved-model replay, and finite output checks."""
import json,sys
import numpy as np
import pandas as pd
import scipy
import lightgbm as lgb
from common import P,PREV,OS,H,EVAL,resolved,load
from residual_hurdle import inputs as mean_inputs,PARAMS
from shape_event import inputs as shape_inputs
from replay_final import replay,probability,MEMBERS,NAME
from deploy import predict


def training(o,bank,y,r65,raw):
    ix,ch=resolved(o);sources=sorted(set(s for s,h in ch))
    fb={s:shape_inputs(s,bank,y,r65,'daily_clock_event') for s in sources}
    initial=mean_inputs(336,bank,y[:46],r65)
    X=np.stack([fb[s][h] for s,h in ch]).reshape(-1,fb[sources[0]].shape[-1]);Y=(y[np.array(ix)-290].ravel()>=3e6).astype(float)
    body=np.stack([raw[f'body_{s}'][h] if s!=336 else initial[1][h] for s,h in ch]).ravel();tail=np.stack([raw[f'tail_prediction_{s}'][h] if s!=336 else initial[2][h] for s,h in ch]).ravel();w=((tail-body)/1e6)**2;w/=w.mean()
    assert max(ix)<o
    return X,Y,w


def main():
    y,bank,r65,anchor,raw=load();full,memberraw=replay(y,bank,r65,anchor,raw);saved=np.load(P/'ensemble_predictions.npz');rng=np.random.default_rng(1903);checks={}
    for k,v in full.items():np.testing.assert_allclose(v,saved[k],rtol=0,atol=1e-7)
    for o in EVAL:
        alt=y.copy();alt[o-290:]=rng.uniform(1,1e9,alt[o-290:].shape)
        b2={k:v.copy() for k,v in bank.items()};r2={k:v.copy() for k,v in r65.items()};raw2={k:v.copy() for k,v in raw.items()}
        for k in b2:
            if k!='levels' and int(k.rsplit('_',1)[-1])>o:b2[k]=rng.uniform(1,1e8,b2[k].shape)
        for s in r2:
            if s>o:r2[s]=rng.uniform(1,1e8,r2[s].shape)
        for k in raw2:
            if int(k.rsplit('_',1)[-1])>o:raw2[k]=rng.uniform(0,1e8,raw2[k].shape)
        for arm in ['daily_clock_event','daily_forecast_shape_event']:
            np.testing.assert_array_equal(shape_inputs(o,b2,alt,r2,arm),shape_inputs(o,bank,y,r65,arm))
        train=training(o,bank,y,r65,raw);changed=training(o,b2,alt,r2,raw2)
        for a,b in zip(train,changed):np.testing.assert_array_equal(a,b)
        parts=[]
        for member in MEMBERS:
            data={k:v.copy() for k,v in memberraw[member].items()}
            for k in data:
                if int(k.rsplit('_',1)[-1])>o:data[k]=rng.uniform(0,1e8,data[k].shape)
            if member!='previous':
                pi=probability(member,o,b2,alt,r2);np.testing.assert_array_equal(pi,memberraw[member][str(o)]);data[str(o)]=pi
            parts.append(predict(o,b2,alt,data))
        np.testing.assert_allclose(np.mean(parts,axis=0),full[f'{NAME}_{o}'],rtol=0,atol=1e-7)
        checks[str(o)]={'future_actual_arrays_and_later_forecast_banks_mutated':True,'features_training_matrices_calibration_and_final_prediction_unchanged':True}
        if o==1439:
            models=[lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(X,label=Y,weight=W),num_boost_round=60) for X,Y,W in [train,changed]]
            x=shape_inputs(o,bank,y,r65,'daily_clock_event');x=x.reshape(-1,x.shape[-1])
            pp=[m.predict(x,num_threads=4).reshape(H,30) for m in models]
            np.testing.assert_array_equal(pp[0],pp[1]);np.testing.assert_array_equal(pp[0],memberraw['daily_clock_gap_weighted'][str(o)])
            checks[str(o)]['actual_retraining_mutation_test_and_saved_model_match']=True
    candidates=0
    for f in P.glob('*_results.json'):
        obj=json.loads(f.read_text());source=f.with_name(f.name.replace('_results.json','_predictions.npz'))
        if not source.exists():continue
        pred=np.load(source);candidates+=len(obj.get('candidates',{}))
        for k,v in pred.items():
            o=int(k.rsplit('_',1)[-1]);assert v.shape==(H,30) and np.isfinite(v).all() and (v>0).all();assert np.max(abs(v/bank[f'latest_{o}']-1))<.100001
        def boundary(info,o):
            if isinstance(info,dict):
                for key,value in info.items():
                    if key in ['max_training_target','training_max_target','calibration_max_target','max_target']:assert value<o
                    elif isinstance(value,dict):boundary(value,o)
        for key,info in obj.get('fits',{}).items():boundary(info,int(key.rsplit('_',1)[-1]))
    perf=json.loads((P/'ensemble_results.json').read_text())['candidates'][NAME]['pooled']
    assert perf['all_five_better_than_previous'] and perf['all_five_better_than_parent']
    result={'status':'passed_new_layer_integrity_checks','tested_variants_including_control':candidates,'new_variants':candidates-1,
            'checks':checks,'saved_model_replay_max_abs':float(max(np.max(abs(v-saved[k])) for k,v in full.items())),
            'performance':perf,'runtime':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'lightgbm':lgb.__version__},
            'scope':'Actual retraining invariance at1439 plus three nontrivial feature/calibration future-mutation tests. These do not remove legacy parent/Sunday selection exposure or establish independent performance/generalization.'}
    (P/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
