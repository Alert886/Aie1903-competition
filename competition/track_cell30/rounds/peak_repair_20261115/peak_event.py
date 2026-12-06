"""Causal hurdle model: distinguish predicted-low but actual-high event risk."""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from asymmetric import P,OLD,OS,H,EVAL,resolved,score,masses,middle,summarize
from risk_veto import features
ARMS=['event_probability','event_probability_size']


def main():
    plan={'arms':ARMS,'threshold':3e6,'event_classifier':'LightGBM binary, no class reweighting, natural event probability, depth2 leaves4 minleaf300 60rounds lr.03 L2=20 seed1903',
          'tail_regressor':'Same fixed capacity, trained only on earlier actual >=3m rows; conditional mean targets in millions; zero prior-event cases use unchanged native distribution',
          'probability_control':'Replace native event probability only, retain native conditional means; missing native tail support uses the earlier observed tail mean',
          'size_arm':'Replace event probability and tail conditional mean, retain native body mean',
          'correction':'middle + .25*clip(new distribution mean-native distribution mean,-.2parent,.2parent)',
          'reason':'99.9847% of the original peak-cohort added MSE occurs where parent forecast<3m, so predicted-high-only routing misses the relevant cases.',
          'validation':'Same historical windows; assess event Brier/logloss and all five forecast metrics separately. No probability threshold/round/cap search; no official hidden-label access.'}
    (P/'peak_event_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));raw=np.load(P/'r65_pure_inputs.npz');r65={o:raw[str(o)] for o in OS};fb={o:features(o,bank,y[:o-290],r65) for o in OS}
    preds={};probs={};fits={};saved_inputs={}
    params={'num_leaves':4,'max_depth':2,'min_data_in_leaf':300,'learning_rate':.03,'lambda_l2':20,'num_threads':4,'seed':1903,'verbosity':-1,'deterministic':True,'force_col_wise':True}
    folder=P/'event_models';folder.mkdir(exist_ok=True)
    for o in OS:
        b=bank[f'latest_{o}'];q=bank[f'quantiles_{o}'];m,_=masses(o,bank,y[:o-290],'group');native_mu=(m*q).sum(0);mask=q>=3e6;p3=(m*mask).sum(0)
        body=np.divide((m*q*~mask).sum(0),1-p3,out=b.copy(),where=1-p3>1e-8)
        ix,ch=resolved(o);anchor=middle(o,bank,y[:o-290])
        if not ix:
            for arm in ARMS:preds[f'{arm}_{o}']=anchor.copy()
            probs[str(o)]=p3;continue
        X=np.stack([fb[s][h] for s,h in ch]).reshape(-1,fb[o].shape[-1]);Y=y[np.array(ix)-290].ravel();labels=Y>=3e6
        assert max(ix)<o and labels.any() and (~labels).any()
        classifier=lgb.train(dict(params,objective='binary'),lgb.Dataset(X,label=labels.astype(float)),num_boost_round=60)
        regressor=lgb.train(dict(params,objective='regression'),lgb.Dataset(X[labels],label=Y[labels]/1e6),num_boost_round=60)
        xp=fb[o].reshape(-1,X.shape[-1]);pi=classifier.predict(xp).reshape(H,30);tail_pred=np.maximum(regressor.predict(xp).reshape(H,30)*1e6,3e6)
        native_tail=np.divide((m*q*mask).sum(0),p3,out=np.full(b.shape,float(Y[labels].mean())),where=p3>1e-8)
        means={'event_probability':native_mu+(pi-p3)*(native_tail-body),
               'event_probability_size':(1-pi)*body+pi*tail_pred}
        for arm,mu in means.items():preds[f'{arm}_{o}']=anchor+.25*np.clip(mu-native_mu,-.2*b,.2*b)
        probs[str(o)]=pi;fits[str(o)]={'max_training_target':max(ix),'training_event_count':int(labels.sum()),'training_rows':len(Y),'min_training_target':min(ix)}
        saved_inputs[f'body_{o}']=body;saved_inputs[f'native_probability_{o}']=p3;saved_inputs[f'native_mean_{o}']=native_mu;saved_inputs[f'tail_prediction_{o}']=tail_pred
        (folder/f'{o}_classifier.txt').write_text(classifier.model_to_string(),encoding='utf8');(folder/f'{o}_tail.txt').write_text(regressor.model_to_string(),encoding='utf8')
        print(o,'observed events',int(labels.sum()),'mean probability',float(pi.mean()),flush=True)
    diagnosis={}
    for o in EVAL:
        labels=y[o-290:o-290+H]>=3e6;learned=probs[str(o)];native=saved_inputs[f'native_probability_{o}'];diagnosis[str(o)]={}
        for name,pp in [('native',native),('learned',learned)]:
            pp=np.clip(pp,1e-8,1-1e-8);diagnosis[str(o)][name]={'brier':float(np.mean((pp-labels)**2)),'logloss':float(-np.mean(labels*np.log(pp)+(1-labels)*np.log1p(-pp))),'average_probability':float(pp.mean()),'actual_fraction':float(labels.mean())}
    result={'plan':plan,'fits':fits,'event_validation':diagnosis,'candidates':summarize(preds,bank,y,ARMS)}
    np.savez_compressed(P/'peak_event_predictions.npz',**preds);np.savez_compressed(P/'peak_event_probability.npz',**probs,**saved_inputs);(P/'peak_event_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
