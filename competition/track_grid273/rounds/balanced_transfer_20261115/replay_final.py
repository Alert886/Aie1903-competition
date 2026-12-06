"""Replay the frozen candidate and verify new-layer chronological boundaries."""
import sys,json,platform
import numpy as np
import pandas as pd
import scipy
import lightgbm as lgb
from common import P,OLD,OS,EVAL,H,G,load,resolved,score
sys.path.insert(0,str(OLD))
from train_joint import feature,CONFIG
from segmented import coefficients,loss
from protected_mask import correction
NAME='expanded_protected_mask100k'


def features(o,y,team,native):
    return feature(o,y[:o-290],team,native,{f'r70_{s}':team[f'{s}_R70'] for s in OS})[0]


def training(o,y,team,native):
    ix,ch=resolved(o)
    assert len(ix)==len(set(ix)) and max(ix)<o
    bank={s:features(s,y,team,native) for s in sorted(set(s for s,h in ch))}
    X=np.stack([bank[s][h] for s,h in ch]).reshape(-1,bank[ch[0][0]].shape[-1])
    b=np.stack([team[f'{s}_R70'][h] for s,h in ch]);Y=y[np.array(ix)-290];A=np.maximum(b,1)
    target=((Y-b)/A).ravel().astype(np.float32);ca,cs=coefficients(Y,b,A)
    return X,target,ca,cs,ix


def predict(o,y,team,native,balanced,model=None):
    if model is None:model=lgb.Booster(model_str=(P/f'segmented_models/{o}_expanded.txt').read_text(encoding='utf8'))
    x=features(o,y,team,native);r=team[f'{o}_R70'];b=balanced[f'p_{o}']
    z=model.predict(x.reshape(-1,x.shape[-1]),num_threads=4).reshape(H,G)
    head=np.maximum(r+np.maximum(r,1)*z,0)
    return b+.25*np.clip(head-b,-.1*b,.1*b)+correction(o,native,b,100000)


def main():
    frame,y,team,native,balanced=load();saved=dict(np.load(P/'protected_mask_predictions.npz'));out={};tests={}
    for o in EVAL+[1728]:
        p=predict(o,y,team,native,balanced);b=balanced[f'p_{o}'];err=float(np.max(abs(p-saved[f'{NAME}_{o}'])))
        assert err<1e-7 and p.shape==(H,G) and np.isfinite(p).all() and (p>=0).all()
        assert np.all(abs(p-b)<=.05*b+1e-7) and np.all(p[b==0]==0)
        out[f'p_{o}']=p;row={'replay_max_abs_error':err,'bound_5pct_pass':True}
        if o in EVAL:
            yy=y[o-290:o-290+H]
            for label,base in [('balanced',b),('gpu1',team[f'{o}_GPU1'])]:
                gain=100*(1-score(yy,p)/score(yy,base));assert (gain>0).all();row['gain_'+label+'_pct']=gain.tolist()
            # Change every unavailable actual and every later-origin prediction.
            changed=y.copy();changed[o-290:]=123456789.0+np.arange(changed[o-290:].size).reshape(changed[o-290:].shape)
            tt={k:(v*17+7654321 if int(k.split('_')[0])>o else v) for k,v in team.items()}
            nn={k:(v*17+7654321 if int(k.split('_')[-1])>o else v) for k,v in native.items()}
            bb={k:(v*17+7654321 if int(k.split('_')[-1])>o else v) for k,v in balanced.items()}
            assert np.array_equal(features(o,y,team,native),features(o,changed,tt,nn))
            original=training(o,y,team,native);mutated=training(o,changed,tt,nn)
            for a,c in zip(original[:4],mutated[:4]):assert np.array_equal(a,c)
            assert np.array_equal(p,predict(o,changed,tt,nn,bb))
            row.update({'future_mutation_invariant':True,'training_max_target':max(original[4]),'training_unique_target_rows':len(original[4])})
            if o==1439:
                x,t,ca,cs,_=mutated
                model=lgb.train(dict(CONFIG,num_threads=4,num_leaves=21,max_depth=5,objective=loss(ca,cs)),lgb.Dataset(x,label=t),num_boost_round=180)
                replay=predict(o,changed,tt,nn,bb,model)
                delta=float(np.max(abs(replay-p)));assert delta<1e-7;row['actual_retrain_max_abs_error']=delta
        tests[str(o)]=row;print('PASS',o,json.dumps(row),flush=True)
    count=0
    for filename in ['relative_joint_predictions.npz','native_actions_predictions.npz','chronological_blend_predictions.npz','segmented_predictions.npz','protected_mask_predictions.npz']:
        file=P/filename
        if not file.exists():continue
        with np.load(file) as bank:
            for key in bank.files:
                p=bank[key];assert p.shape==(H,G) and np.isfinite(p).all() and (p>=0).all();count+=1
    # Use previously verified original submission's column and timestamp template.
    anatomy=json.loads((P/'anatomy.json').read_text());columns=anatomy['columns'];times=anatomy['test_timestamps']
    assert columns==frame.columns.tolist() and len(times)==H and len(set(times))==H
    assert (pd.to_datetime(times).to_series().diff().dropna()==pd.Timedelta(minutes=5)).all()
    folder=P/'exports';folder.mkdir(exist_ok=True)
    rows=[columns]+[[t,*p] for t,p in zip(times,out['p_1728'].tolist())]
    payload={'filename':'grid273_BALANCED_CORE_MASK_GUARDED_20261115.csv','rows':rows}
    (folder/'payload.json').write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
    report={'status':'passed_new_layer_checks','origins':tests,'prediction_arrays_checked':count,
            'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'lightgbm':lgb.__version__},
            'scope':'New-layer training, features and inference only. Fixed source forecasts and previously selected legacy blend are not a new blind benchmark; source Sunday exposure is not removed.'}
    (P/'verification.json').write_text(json.dumps(report,indent=2));print('Final replay and export payload ready',flush=True)


if __name__=='__main__':main()
