"""Sequential fixed-protocol experiments and frozen combinations."""
import argparse
import time
import numpy as np
from methods import HERE,ROOT,Cache,load_cell217,generate,read,save,sha,row,score_flat


def lora(origin):
    stage = {576:'tune',864:'confirm',1152:'audit'}[origin]
    folder = ROOT/'research_round4_20261012/lora_gpu_verified'
    path = folder/f'{stage}_predictions.npz'
    assert sha(path) == read(folder/'verification.json')[f'{stage}_prediction_sha256']
    a = np.load(path,allow_pickle=False)
    return a['candidate'],a['base'],sha(path)


def build(origin, names, formulas, cache, values, plan):
    needed = set(n for n in names if n in plan['candidate_names'])
    for name in names:
        if name in formulas: needed.update(formulas[name]['members'])
    base,preds,meta=generate(values[:origin].copy(),origin,[n for n in plan['candidate_names'] if n in needed],cache,plan)
    prior,lbase,digest=lora(origin)
    np.testing.assert_array_equal(base,lbase)
    for name in names:
        if name in formulas:
            formula=formulas[name]
            pred=np.mean([preds[n] for n in formula['members']],axis=0)
            if formula['lora_delta']: pred=pred+(prior-base)
            preds[name]=np.clip(pred,0,None)
            meta[name]={'formula':formula,'round4_lora_prediction_sha256':digest}
    return base,{n:preds[n] for n in names},meta,prior


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['screen','confirm','audit'])
    args=p.parse_args()
    out=HERE/'run1';out.mkdir(exist_ok=True)
    path=out/f'{args.stage}.json'
    if path.exists():raise FileExistsError(path)
    plan=read(HERE/'plan.json')
    origin=plan['origins'][args.stage]
    _,_,_,values=load_cell217(ROOT/'data')
    cache=Cache(sha(ROOT/'data/cell_217_train.csv'))
    frozen_path=out/'frozen.json'
    if args.stage=='screen':
        names=plan['candidate_names'];formulas={}
    else:
        frozen=read(frozen_path)
        for name,digest in frozen['hashes'].items():assert sha(HERE/name)==digest,name
        prev=read(out/('screen.json' if args.stage=='confirm' else 'confirm.json'))
        names=[r['name'] for r in prev['rows'] if r['passes_gate']]
        formulas=frozen['formulas']
        if not names:
            print('NO_ELIGIBLE_CANDIDATES');return
    start=time.perf_counter()
    base,preds,meta,prior=build(origin,names,formulas,cache,values,plan)
    # Current validation labels are accessed only after all forecasts exist.
    actual=values[origin:origin+289]
    ref=score_flat(actual,base)
    rows=[row(n,actual,preds[n],ref) for n in names]
    if args.stage=='screen':
        eligible=sorted([r for r in rows if r['passes_gate']],key=lambda r:(r['relative_mean'],r['name']))
        if len(eligible)>=2:
            formulas['top2_average']={'members':[r['name'] for r in eligible[:2]],'lora_delta':False}
        if eligible:
            formulas['best_plus_lora']={'members':[eligible[0]['name']],'lora_delta':True}
        for n,f in formulas.items():
            pred=np.mean([preds[k] for k in f['members']],axis=0)
            if f['lora_delta']:pred=pred+(prior-base)
            preds[n]=np.clip(pred,0,None)
            rows.append(row(n,actual,preds[n],ref))
            meta[n]={'formula':f}
        eligible=sorted([r for r in rows if r['passes_gate']],key=lambda r:(r['relative_mean'],r['name']))
        chosen=eligible[0]['name'] if eligible else None
        hashes={n:sha(HERE/n) for n in ['plan.json','methods.py','run.py','export_gpu.py']}
        save(frozen_path,{'champion':chosen,'formulas':formulas,'hashes':hashes,
                         'no_champion_reselection_after_screen':True,'round4_sources_sha256':{n:sha(ROOT/'research_round4_20261012'/n) for n in ['pilot.py','plan.json']},'data_sha256':sha(ROOT/'data/cell_217_train.csv')})
    else:chosen=frozen['champion']
    np.savez_compressed(out/f'{args.stage}_predictions.npz',base=base,prior_lora=prior,**preds)
    report={'stage':args.stage,'origin':origin,'champion':chosen,'rows':rows,'reference':ref,
            'prior_lora':row('prior_lora',actual,prior,ref),'fit':meta,'seconds':time.perf_counter()-start,
            'prediction_sha256':sha(out/f'{args.stage}_predictions.npz'),'cache_hashes':cache.used,
            'history_is_exposed':True,'submitted':False,'adopted':False}
    save(path,report)
    print({'stage':args.stage,'champion':chosen,'results':[{'name':r['name'],'gain_percent':100*(1-r['relative_mean']),'wins':r['wins'],'pass':r['passes_gate']} for r in rows]})


if __name__=='__main__':main()
