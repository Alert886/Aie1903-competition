"""Freeze development-selected recipes, train only the selected adapter, and evaluate once."""
import argparse,re,time
import lightgbm as lgb
from support import *
from trees import bank,extra
from cpu_models import absolute_weights
from calibration import design
from screen_next import bounded


def selected_tree(origin,member):
    match=re.fullmatch(r'log_l1_l(\d+)_n(\d+)',member);assert match,member
    leaves,rounds=map(int,match.groups())
    out=ROOT/f'runs/selected_tree/{origin}';out.mkdir(parents=True,exist_ok=True)
    history=Data().values[:origin].copy();x,y,p,_=bank(history,origin)
    x=x.reshape(-1,x.shape[-1]);y=y.ravel();p=p.ravel();w,_=absolute_weights(y,p)
    target=np.clip(np.log1p(y)-np.log1p(p),-3,3)
    model=lgb.train({'objective':'regression_l1','alpha':.4,'learning_rate':.025,'num_leaves':leaves,
        'min_data_in_leaf':1500,'lambda_l2':100.,'max_bin':127,'verbosity':-1,'num_threads':4,'seed':42,
        'deterministic':True,'force_col_wise':True},
        lgb.Dataset(x,label=target,weight=np.clip(w*(p+1),.05,50.),categorical_feature=[12]),num_boost_round=rounds)
    text=model.model_to_string();(out/f'{member}.txt').write_text(text,encoding='utf-8')
    features=extra(history,origin);features=features.reshape(-1,features.shape[-1]);delta=model.predict(features).reshape(289,217)
    np.testing.assert_array_equal(delta,lgb.Booster(model_str=text).predict(features).reshape(289,217))
    pred=np.maximum(np.expm1(np.log1p(raw(origin))+np.clip(delta,-1,1)),0)
    if origin in DEV:np.testing.assert_array_equal(pred,np.load(ROOT/f'runs/trees/{origin}/{member}.npy'))
    np.save(out/f'{member}.npy',pred)
    return pred


def apply_recipe(recipe,base,aux,origin):
    c=np.asarray(recipe['coefficients']);groups=np.digitize(base,[3e5,1e6])
    return np.maximum(base+c[:3][groups]*(bounded(base,aux)-base)+design(base,origin,recipe['calibration'])@c[3:],0)


def freeze():
    target=ROOT/'runs/frozen.json';assert not target.exists(),'Frozen recipes must never be overwritten'
    rows=read_json(ROOT/'runs/refit/screen.json');qualified=[r for r in rows if r['strict_pass'] and r['optimizer_success']]
    assert qualified
    best=qualified[0]
    allfive=[r for r in qualified if all(x['wins']==5 for x in r['folds'])]
    second=min(allfive,key=lambda r:r['mean_ratio']) if allfive else qualified[1]
    for r in [best,second]:assert r['recipe']['family']=='tree'
    state={'selected':[best,second],'time_unix':time.time(),'protocol_sha256':sha(ROOT/'protocol.json'),
        'source_sha256':{n:sha(ROOT/n) for n in ['support.py','trees.py','calibration.py','screen_next.py','refit_blend.py','finalize.py']},
        'confirmation_used_for_selection':False,'all_history_previously_exposed':True,'selection_rule':'Best development mean under four-metric guardrail; plus best all-five-metrics development recipe.'}
    write_json(target,state);print('FROZEN',[r['name'] for r in state['selected']],flush=True)


def check_frozen():
    frozen=read_json(ROOT/'runs/frozen.json');assert frozen['protocol_sha256']==sha(ROOT/'protocol.json')
    for n,h in frozen['source_sha256'].items():assert sha(ROOT/n)==h,n
    return frozen


def confirm():
    frozen=check_frozen();assert not (ROOT/'runs/confirmation.json').exists(),'Confirmation is one-time; no retuning'
    members={r['recipe']['member'] for r in frozen['selected']}
    predictions={(m,o):selected_tree(o,m) for m in members for o in CONFIRM}
    records=[]
    for selected in frozen['selected']:
        recipe=selected['recipe'];name=selected['name']
        pp={o:apply_recipe(recipe,current(o),predictions[recipe['member'],o],o) for o in CONFIRM}
        result=evaluate(pp,CONFIRM);result.update(name=name,recipe=recipe,development=selected)
        result['retained']=bool(result['strict_pass'] and selected['strict_pass'])
        save_predictions(ROOT/'runs/confirmation'/name,pp);records.append(result)
        print('CONFIRM',name,100*(1-result['mean_ratio']),result['retained'],[(r['origin'],100*(1-r['relative_mean']),r['wins'],100*(r['worst_ratio']-1)) for r in result['folds']],flush=True)
    write_json(ROOT/'runs/confirmation.json',records)


def final():
    frozen=check_frozen();records=read_json(ROOT/'runs/confirmation.json')
    # Preserve both tested outcomes, but export deployable candidates only for those meeting the registered rule.
    retained=[r for r in records if r['retained']]
    out=ROOT/'runs/final';out.mkdir(parents=True,exist_ok=True);metadata=[]
    aux={m:selected_tree(1728,m) for m in {r['recipe']['member'] for r in retained}}
    data=Data();import pandas as pd
    for r in retained:
        pred=apply_recipe(r['recipe'],current(1728),aux[r['recipe']['member']],1728)
        f=pd.DataFrame(pred,columns=data.columns);f.insert(0,'timestamp',data.timestamps[1728:])
        path=out/(r['name']+'_candidate.csv');assert not path.exists();f.to_csv(path,index=False)
        loaded=pd.read_csv(path);assert loaded.shape==(289,218) and loaded.columns.tolist()==['timestamp',*data.columns]
        assert np.isfinite(loaded[data.columns]).all().all() and (loaded[data.columns]>=0).all().all()
        np.testing.assert_allclose(loaded[data.columns],pred,rtol=1e-14,atol=1e-7)
        metadata.append({'name':r['name'],'file':path.name,'sha256':sha(path),'shape':list(f.shape),'submitted':False})
    write_json(out/'candidates.json',metadata);print('EXPORTED',len(metadata),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','verify','confirm','final']);a=p.parse_args()
    if a.mode=='freeze':freeze()
    elif a.mode=='confirm':confirm()
    elif a.mode=='final':final()
    else:
        for m in {r['recipe']['member'] for r in check_frozen()['selected']}:
            for origin in DEV:selected_tree(origin,m)
        print('DEVELOPMENT_RELOAD_EXACT',flush=True)
