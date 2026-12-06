"""Small deterministic state-interaction trees, selected using matured forecasts only."""
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round48_fit import history_features, load_quantiles
from round49_constrained import load_pool

OUT=ROOT.parent/'round50_cell30_state_trees_20261104'
KINDS=('joint','mean','median')


def register():
    assert not (OUT/'plan.json').exists()
    previous=read(ROOT.parent/'round49_cell30_constrained_mixture_20261104/plan.json')
    write(OUT/'plan.json',dict(hypothesis='Linear state residuals miss interactions between historical burst risk and expert tail disagreement. Test shallow trees with fixed capacity, three fixed losses, no outer hyperparameter search.',
        origins=list(ORIGINS),outer=list(OUTER),experts=previous['experts'],reference_hashes=previous['reference_hashes'],
        kinds=list(KINDS),primary='causal_selected',num_leaves=8,max_depth=3,num_boost_round=64,
        learning_rate=.03,min_data_in_leaf=512,lambda_l2=10,seed=42,feature_fraction=1.,bagging_fraction=1.,
        joint_objective='four smooth absolute-risk terms plus fixed local quadratic RMSE surrogate, normalized by training reference errors; epsilon=.05*reference_MAE',
        output_rule='quarter of learned absolute residual; capped at +/-0.15*reference; no target-flow routing',
        selection='joint default before any mature noncold policy forecast; later choose lowest mean ratio among policies improving >=4 pooled metrics and >=4 on majority complete past blocks with max ratio1.02; otherwise keep reference',
        crossfit='5 destination cell groups excluded; all complete calibration labels end before origin',
        no_current_or_future_labels=True,no_outer_hyperparameter_tuning=True,automatic_submission=False,
        historical_selection_exposed=True,weekend_validation=False))
    print('REGISTERED',OUT)


def make_features(prefix,o,b,ex):
    scale=np.maximum(np.median(prefix,axis=0),1.)
    lower=np.quantile(prefix,.1,axis=0);upper=np.quantile(prefix,.9,axis=0)
    profiles=np.stack([np.log1p(scale/1e6),np.clip((upper-lower)/scale,0,10)/10,
        np.clip(prefix.std(0)/scale,0,5)/5,(prefix<=3e5).mean(0)],-1)
    phase=(o+np.arange(H)-2)*2*np.pi/288
    f=[np.log1p(b/1e6)[...,None],np.clip((ex-b[...,None])/np.maximum(b[...,None],3e5),-2,2),
       history_features(prefix,o,b),np.broadcast_to(profiles,(H,30,4)),
       np.broadcast_to(np.stack([np.sin(phase),np.cos(phase)],-1)[:,None,:],(H,30,2))]
    x=np.concatenate(f,-1)
    assert np.isfinite(x).all()
    return x


def train_model(x,truth,base,kind,plan):
    y=truth.ravel()/1e6;b=base.ravel()/1e6;target=y-b
    normal=metrics(truth,base);mae=normal[0]/1e6;rmse=normal[1]/1e6
    eps=max(.05*mae,1e-6);n=len(y)
    weight=np.full(n,1/max(mae,1e-8))
    for threshold,index in [(0,2),(.3,3),(1,4)]:
        m=y>0 if threshold==0 else y>=threshold
        assert m.any()
        weight[m]+=n/(m.sum()*y[m]*max(normal[index]/100,1e-8))
    def joint(pred,data):
        err=pred-target;root=np.sqrt(err**2+eps**2)
        grad=(weight*err/root+err/max(rmse**2,1e-12))/5
        hess=(weight*eps**2/root**3+1/max(rmse**2,1e-12))/5
        return grad,hess
    params=dict(objective=joint if kind=='joint' else ('regression' if kind=='mean' else 'regression_l1'),
        verbosity=-1,num_threads=4,deterministic=True,force_col_wise=True,feature_pre_filter=False,
        **{k:plan[k] for k in ['num_leaves','max_depth','learning_rate','min_data_in_leaf','lambda_l2','seed','feature_fraction','bagging_fraction']})
    return lgb.train(params,lgb.Dataset(x.reshape(n,-1),label=target,free_raw_data=False),num_boost_round=plan['num_boost_round'])


def select(o,y,predictions,base):
    prior=[s for s in mature(o) if mature(s)]
    if not prior:return 'joint',dict(reason='fixed_cold_start',origins=[])
    yy=np.concatenate([y[s:s+H] for s in prior]);bb=metrics(yy,np.concatenate([base[s] for s in prior]))
    rows=[]
    for k in KINDS:
        v=metrics(yy,np.concatenate([predictions[k][s] for s in prior]))
        counts=[int((metrics(y[s:s+H],predictions[k][s])<metrics(y[s:s+H],base[s])).sum()) for s in prior]
        qualifies=bool((v<bb).sum()>=4 and sum(c>=4 for c in counts)>len(counts)/2 and max(v/bb)<=1.02)
        rows.append(dict(kind=k,mean_ratio=float((v/bb).mean()),qualifies=qualifies,metrics=v.tolist(),blocks=counts))
    eligible=[r for r in rows if r['qualifies']]
    chosen=min(eligible,key=lambda r:(r['mean_ratio'],KINDS.index(r['kind'])))['kind'] if eligible else 'reference'
    return chosen,dict(origins=prior,last_label=max(prior)+H-1,candidates=rows)


def fit():
    assert not (OUT/'frozen.json').exists()
    plan=read(OUT/'plan.json');prefix,base,pool=load_pool(plan)
    xs={};ps={k:{} for k in (*KINDS,'causal_selected')};records=[];hashes={}
    for o in ORIGINS:
        xs[o]=make_features(prefix[o],o,base[o],pool[o]);prior=mature(o)
        folder=OUT/f'predictions/{o}';folder.mkdir(parents=True,exist_ok=True)
        for k in KINDS:
            p=base[o].copy()
            for group in range(5) if prior else []:
                dest=np.arange(30)%5==group;tr=~dest
                x=np.concatenate([xs[s][:,tr] for s in prior]);y=np.concatenate([prefix[o][s:s+H,tr] for s in prior]);b=np.concatenate([base[s][:,tr] for s in prior])
                model=train_model(x,y,b,k,plan)
                raw=model.predict(xs[o][:,dest].reshape(-1,x.shape[-1]))
                delta=raw.reshape(H,dest.sum())*1e6
                p[:,dest]+=np.clip(.25*delta,-.15*base[o][:,dest],.15*base[o][:,dest])
                model_path=folder/f'{k}_group{group}.txt'
                model_path.write_text(model.model_to_string(),encoding='utf-8')
                restored=lgb.Booster(model_str=model_path.read_text(encoding='utf-8'))
                np.testing.assert_array_equal(restored.predict(xs[o][:,dest].reshape(-1,x.shape[-1])),raw)
            ps[k][o]=p
            assert np.isfinite(p).all() and (p>=0).all()
        chosen,record=select(o,prefix[o],ps,base)
        ps['causal_selected'][o]=(base[o] if chosen=='reference' else ps[chosen][o]).copy()
        for k in ps:
            np.save(folder/f'{k}.npy',ps[k][o]);hashes[f'{o}/{k}']=sha(folder/f'{k}.npy')
        record.update(origin=o,chosen=chosen,training_origins=prior,last_training_label=max(prior)+H-1 if prior else None)
        write(folder/'fit.json',record);records.append(record);print('FROZEN',o,chosen,flush=True)
    write(OUT/'frozen.json',dict(records=records,prediction_hashes=hashes,lightgbm=lgb.__version__,outer_scored=False))


def score():
    assert not (OUT/'evaluation.json').exists()
    frozen=read(OUT/'frozen.json');y=pd.read_csv(ROOT/'data/cell30/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    ref={o:np.load(R48/f'predictions/{o}/R45_style_causal_rebuild.npy') for o in OUTER}
    truth=np.concatenate([y[o:o+H] for o in OUTER]);baseline=metrics(truth,np.concatenate([ref[o] for o in OUTER]))
    rows=[];comparisons=[];blocks=[]
    for k in ['reference',*KINDS,'causal_selected']:
        ps={}
        for o in OUTER:
            if k=='reference':ps[o]=ref[o]
            else:
                path=OUT/f'predictions/{o}/{k}.npy';assert sha(path)==frozen['prediction_hashes'][f'{o}/{k}'];ps[o]=np.load(path)
        v=metrics(truth,np.concatenate([ps[o] for o in OUTER]));counts=[]
        rows.append(dict(model=k,**dict(zip(METRICS,v))))
        for o in OUTER:
            s=metrics(y[o:o+H],ps[o]);counts.append(int((s<metrics(y[o:o+H],ref[o])).sum()))
            blocks.append(dict(model=k,origin=o,**dict(zip(METRICS,s))))
        accept=bool((v<baseline).sum()>=4 and sum(c>=4 for c in counts)>=2 and max(v/baseline)<=1.02)
        comparisons.append(dict(model=k,mean_ratio=float((v/baseline).mean()),improved_metrics=int((v<baseline).sum()),blocks=counts,
            qualifies=accept,reaches_target=bool(accept and (v/baseline).mean()<=.99)))
    pd.DataFrame(rows).to_csv(OUT/'pooled_metrics.csv',index=False);pd.DataFrame(blocks).to_csv(OUT/'fold_metrics.csv',index=False)
    write(OUT/'evaluation.json',dict(pooled=rows,comparisons=comparisons,primary=comparisons[-1],automatic_submission=False))
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','fit','score']);a=p.parse_args()
    {'plan':register,'fit':fit,'score':score}[a.stage]()
