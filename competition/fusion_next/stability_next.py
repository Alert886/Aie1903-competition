"""Seed sensitivity of the unchanged half-strength recipe; no reselection on confirmation."""
import argparse,importlib.util,sys
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('next_neural',here/'neural.py')
neural=importlib.util.module_from_spec(spec);sys.modules['next_neural']=neural;spec.loader.exec_module(neural)
sys.path.insert(0,str(here))
from support import *
from finalize import apply_recipe
from guard import checked


def selection():
    target=ROOT/'runs/tradeoff_selected.json';assert not target.exists();checked()
    confirmation=read_json(ROOT/'runs/guard_confirmation.json')
    # Guard records are already sorted by development score, not confirmation score.
    chosen=next(r for r in confirmation if r['user_four_metric_rule_pass'])
    selected=chosen['development'];recipe=dict(selected['recipe'])
    recipe['coefficients']=(np.asarray(recipe['coefficients'])*selected['strength']).tolist()
    write_json(target,{'name':selected['name'],'recipe':recipe,'seed':42,'steps':600,
        'seeds_to_audit':[42,1903,2026],'origins':sorted(DEV+CONFIRM),
        'selection':'Top development-ranked eligible fixed half-strength recipe. Seed 42 remains the candidate; other seeds are sensitivity analysis only.',
        'user_four_metric_rule_pass':True,'registered_strict_pass':False,
        'limitation':'Origin 576 mean of five relative errors worsens slightly despite four improved metrics. Historical windows reused; not independent validation.',
        'source_sha256':{n:sha(ROOT/n) for n in ['neural.py','support.py','stability_next.py','guard.py']},
        'guard_sha256':sha(ROOT/'runs/guard_frozen.json'),'time_unix':time.time()})
    print('SELECTED_TRADEOFF',selected['name'],flush=True)


def checked_selection():
    s=read_json(ROOT/'runs/tradeoff_selected.json')
    for n,h in s['source_sha256'].items():assert sha(ROOT/n)==h,n
    assert s['guard_sha256']==sha(ROOT/'runs/guard_frozen.json')
    return s


def run():
    selected=checked_selection();recipe=selected['recipe'];name,step=recipe['member'].split('@');step=int(step)
    cfg=next(c for c in neural.configurations() if c.name==name)
    predictions={};results=[];origins=selected['origins']
    for seed in selected['seeds_to_audit']:
        cfg.seed=seed;predictions[seed]={}
        for origin in origins+[1728]:
            neural.train(cfg,origin)
            aux=np.load(ROOT/f'runs/neural/{name}/seed{seed}/{origin}/prediction{step:04}.npy')
            predictions[seed][origin]=aux
        pp={o:apply_recipe(recipe,current(o),predictions[seed][o],o) for o in origins+[1728]}
        r=evaluate(pp,origins);r['seed']=seed
        r['user_four_metric_rule_pass']=bool(all(f['wins']>=4 and f['worst_ratio']<=1.02 for f in r['folds']) and r['mean_ratio']<1)
        save_predictions(ROOT/f'runs/tradeoff/seed{seed}',pp);results.append(r)
        print('STABILITY',seed,100*(1-r['mean_ratio']),r['strict_pass'],r['user_four_metric_rule_pass'],[f['wins'] for f in r['folds']],flush=True)
    ensemble={o:apply_recipe(recipe,current(o),np.mean([predictions[s][o] for s in selected['seeds_to_audit']],axis=0),o) for o in origins+[1728]}
    r=evaluate(ensemble,origins);r['seed']='equal_average'
    r['user_four_metric_rule_pass']=bool(all(f['wins']>=4 and f['worst_ratio']<=1.02 for f in r['folds']) and r['mean_ratio']<1)
    save_predictions(ROOT/'runs/tradeoff/ensemble',ensemble);results.append(r)
    write_json(ROOT/'runs/tradeoff_stability.json',results)
    # This is an explicitly labelled trade-off candidate, not a strict pass or replacement.
    import pandas as pd
    data=Data();out=ROOT/'runs/tradeoff_final';out.mkdir(exist_ok=True);path=out/'cycle_lstm_guarded_seed42.csv';assert not path.exists()
    pred=np.load(ROOT/'runs/tradeoff/seed42/1728.npy');df=pd.DataFrame(pred,columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:]);df.to_csv(path,index=False)
    loaded=pd.read_csv(path);assert loaded.shape==(289,218) and loaded.columns.tolist()==['timestamp',*data.columns]
    assert np.isfinite(loaded[data.columns]).all().all() and (loaded[data.columns]>=0).all().all()
    np.testing.assert_allclose(loaded[data.columns],pred,rtol=1e-14,atol=1e-7)
    write_json(out/'candidate.json',{'file':path.name,'sha256':sha(path),'seed':42,'default_replacement':False,
        'user_four_metric_rule_pass':True,'registered_strict_pass':False,'submitted':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['select','run']);a=p.parse_args()
    {'select':selection,'run':run}[a.mode]()
