"""Freeze selection, evaluate unchanged recipe, and export an unsubmitted candidate."""
import argparse,time
import lightgbm as lgb
from common import *
from cpu_models import features,historical_bank,absolute_weights

def recurrent(name,origin):
    if name=='previous_fixed300':return np.load(ROBUST/f'runs/final/lstm_{origin}.npy')
    arrays=[]
    for seed in [42,1903,2026]:
        path=ROOT/f'runs/sqrt_confirmation/sqrt_q40/seed{seed}/{origin}/prediction0600.npy'
        if not path.exists() and seed==42 and origin in DEV:path=ROBUST/f'runs/steps/sqrt_q40/seed42/{origin}/prediction0600.npy'
        arrays.append(np.load(path))
    return np.mean(arrays,axis=0)

def apply(base,tree,lstm,coefficients):
    groups=np.digitize(base,[3e5,1e6]);c=np.asarray(coefficients)
    return base+c[:3][groups]*(blend(base,tree,'bounded_log',1)-base)+c[3:][groups]*(blend(base,lstm,'bounded_log',1)-base)

def freeze():
    target=ROOT/'runs/frozen.json';assert not target.exists(),'Frozen selection is immutable'
    data=Data();rows=[]
    for r in read_json(ROOT/'runs/gated/screen.json'):
        source=r['members'][0]
        predictions={o:apply(enhanced(o),np.load(ROOT/f'runs/cpu/tree_refine/{o}/{source}.npy'),
            recurrent(r['members'][1],o),r['coefficients']) for o in DEV}
        score=evaluate(data,predictions,DEV);score['target_1pct']=bool(score['target_1pct']);score.update(selection=r,recurrent_seeds=[42,1903,2026]);rows.append(score)
    rows.sort(key=rank);write_json(ROOT/'runs/three_seed_development.json',rows)
    # Prefer stronger shrinkage and the established log-LSTM when gains differ by <= 0.02 percentage points.
    qualified=[r for r in rows if r['target_1pct']]
    assert qualified,'No candidate reaches the registered development threshold'
    near=[r for r in qualified if r['mean_ratio']<=qualified[0]['mean_ratio']+.0002]
    near.sort(key=lambda r:(r['selection']['members'][1]!='previous_fixed300',-r['selection']['penalty']))
    winner=near[0];winner['freeze_time_unix']=time.time();winner['protocol_sha256']=sha(ROOT/'protocol.json')
    winner['source_hashes']={n:sha(ROOT/n) for n in ['common.py','cpu_models.py','tree_refine.py','gated.py','gated_plan.json','finish.py']}
    winner['confirmation_labels_used_for_selection']=False
    write_json(target,winner)
    print('FROZEN',winner['selection']['name'],100*(1-winner['mean_ratio']),flush=True)

def selected_tree(history,origin):
    out=ROOT/f'runs/final_models/{origin}';out.mkdir(parents=True,exist_ok=True)
    x,y,p,times=historical_bank(history,origin);x=x.reshape(-1,x.shape[-1]);y=y.ravel();p=p.ravel()
    target=np.clip(np.log1p(y)-np.log1p(p),-3,3);w,_=absolute_weights(y,p);weight=np.clip(w*(p+1),.1,30)
    model=lgb.train({'objective':'regression_l1','learning_rate':.025,'num_leaves':7,'min_data_in_leaf':1000,
        'lambda_l2':100.,'max_bin':63,'verbosity':-1,'num_threads':4,'seed':42,'deterministic':True,'force_col_wise':True},
        lgb.Dataset(x,label=target,weight=weight,categorical_feature=[12]),num_boost_round=120)
    text=model.model_to_string();(out/'tree.txt').write_text(text,encoding='utf-8')
    future=features(history,origin);future=future.reshape(-1,future.shape[-1])
    corr=model.predict(future);np.testing.assert_array_equal(corr,lgb.Booster(model_str=text).predict(future))
    pred=np.maximum(np.expm1(np.log1p(raw(origin))+np.clip(corr.reshape(289,217),-1,1)),0)
    if origin in DEV:
        np.testing.assert_array_equal(pred,np.load(ROOT/f'runs/cpu/tree_refine/{origin}/gbmr_p1.0_r0.0_leaf1000_n120.npy'))
    np.save(out/'tree.npy',pred)
    return pred

def evaluate_frozen(origins,final=False):
    frozen=read_json(ROOT/'runs/frozen.json');assert frozen['protocol_sha256']==sha(ROOT/'protocol.json')
    for n,h in frozen['source_hashes'].items():assert sha(ROOT/n)==h,n
    r=frozen['selection'];data=Data();preds={};start=time.perf_counter()
    for o in origins:
        history=data.values[:o].copy();tree=selected_tree(history,o)
        pred=apply(enhanced(o),tree,recurrent(r['members'][1],o),r['coefficients'])
        assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
        np.save(ROOT/f'runs/final_models/{o}/candidate.npy',pred);preds[o]=pred
    if final:
        import pandas as pd
        frame=pd.DataFrame(preds[1728],columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:])
        path=ROOT/'runs/cell_217_frontier_candidate.csv';frame.to_csv(path,index=False)
        reloaded=pd.read_csv(path)
        assert reloaded.shape==(289,218) and reloaded.columns.tolist()==['timestamp',*data.columns]
        np.testing.assert_allclose(reloaded[data.columns],preds[1728],rtol=1e-14,atol=1e-7)
        write_json(ROOT/'runs/final_candidate.json',{'sha256':sha(path),'rows':289,'cells':217,'submitted':False,'seconds':time.perf_counter()-start})
    else:
        result=evaluate(data,preds,origins);result['target_1pct']=bool(result['target_1pct']);result['seconds']=time.perf_counter()-start
        result['all_history_previously_exposed']=True;write_json(ROOT/'runs/confirmation.json',result)
        print('CONFIRMATION',100*(1-result['mean_ratio']),result['strict_pass'],result['target_1pct'],
              [(r['origin'],100*(1-r['relative_mean']),r['wins']) for r in result['folds']],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','confirm','predict','verify_tree']);a=p.parse_args()
    if a.mode=='freeze':freeze()
    elif a.mode=='confirm':evaluate_frozen(CONFIRM)
    elif a.mode=='verify_tree':
        for o in DEV:selected_tree(Data().values[:o],o)
    else:evaluate_frozen([1728],True)
