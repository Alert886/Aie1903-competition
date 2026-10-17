"""Evaluation-only access to old predictions; never imported by training code."""
import argparse,time
import numpy as np
import pandas as pd
from innovation import ROOT,DEV,CONF,ALL,H,Data,METRICS,configs,run_one,read_json,write_json,sha,source_hash,check_registration

REFERENCES={
 'best_pure_lstm':ROOT.parent/'lstm_accuracy_next/runs/final/ensemble/equal_average',
 'latest_fusion':ROOT.parent/'accuracy_seed_next/runs/objective_blend/equal_average'}

def summarize(paths,origins):
    from innovation import metrics
    data=Data();rows=[];relations={}
    for origin in origins:
        p=np.load(paths(origin));score=metrics(data.values[origin:origin+H],p)
        refs={name:metrics(data.values[origin:origin+H],np.load(base/f'{origin}.npy')) for name,base in REFERENCES.items()}
        rows.append(dict(origin=origin,metrics=score,relative={name:[score[k]/r[k] for k in METRICS] for name,r in refs.items()}))
    for name in REFERENCES:
        ratios=np.array([row['relative'][name] for row in rows])
        relations[name]=dict(mean_ratio=float(ratios.mean()),improvement_percent=float(100*(1-ratios.mean())),
            metric_mean_ratios=dict(zip(METRICS,ratios.mean(0).tolist())),fold_mean_ratios=dict(zip(map(str,origins),ratios.mean(1).tolist())),
            improved_metric_means=int((ratios.mean(0)<1).sum()),improved_folds=int((ratios.mean(1)<1).sum()),
            worst_ratio=float(ratios.max()))
    return dict(rows=rows,comparisons=relations)

def freeze():
    check_registration();target=ROOT/'runs/frozen.json';assert not target.exists()
    ranked=[]
    for cfg in configs():
        summary=summarize(lambda t: ROOT/'runs/dev'/cfg['id']/str(t)/'prediction.npy',DEV)
        ranked.append(dict(config=cfg,**summary))
    def key(row):
        x=row['comparisons']['best_pure_lstm'];return (x['improved_metric_means']!=5,
            not(x['mean_ratio']<1 and x['improved_folds']>=2),x['mean_ratio'],x['worst_ratio'],row['config']['id'])
    ranked.sort(key=key);selected=[]
    for i,row in enumerate(ranked[:2]):
        selected.append(dict(id=f'candidate{i}',config=row['config'],development=row))
    record=dict(created_epoch=time.time(),source_hash=source_hash(),registration_sha256=sha(ROOT/'runs/registration.json'),
        evaluator_sha256=sha(__file__),selection='Registered DEV ordering; no confirmation accessed',selected=selected,ranking=ranked)
    write_json(target,record)
    # Standard handoff format, deterministic methods have no fabricated seeds.
    for row in selected:
        for origin in DEV:
            path=ROOT/'runs/final'/row['id']/str(origin);path.mkdir(parents=True,exist_ok=True)
            np.save(path/'prediction.npy',np.load(ROOT/'runs/dev'/row['config']['id']/str(origin)/'prediction.npy'))
    print([(r['config']['id'],r['development']['comparisons']) for r in selected])

def final():
    check_registration();record=read_json(ROOT/'runs/frozen.json')
    assert record['source_hash']==source_hash() and record['evaluator_sha256']==sha(__file__)
    data=Data();start=time.perf_counter();summaries={}
    for row in record['selected']:
        cfg=row['config'];cid=row['id']
        for origin in ALL:
            directory=ROOT/'runs/final'/cid/str(origin)
            if origin in DEV:
                import shutil
                directory.mkdir(parents=True,exist_ok=True)
                for name in ['prediction.npy','model.npz','complete.json']:
                    shutil.copyfile(ROOT/'runs/dev'/cfg['id']/str(origin)/name,directory/name)
            else:run_one(data,cfg,origin,directory)
            if origin==1728:
                pred=np.load(directory/'prediction.npy');frame=pd.DataFrame(pred,columns=data.columns)
                frame.insert(0,'timestamp',data.timestamps[origin:origin+H].astype(str));frame.to_csv(directory/'candidate.csv',index=False)
        summaries[cid]=dict(config=cfg,development=summarize(lambda t:ROOT/'runs/final'/cid/str(t)/'prediction.npy',DEV),
                           confirmation=summarize(lambda t:ROOT/'runs/final'/cid/str(t)/'prediction.npy',CONF),
                           sixfold=summarize(lambda t:ROOT/'runs/final'/cid/str(t)/'prediction.npy',sorted(DEV+CONF)))
    write_json(ROOT/'runs/final_summary.json',summaries)
    write_json(ROOT/'runs/final_time.json',dict(cpu_wall_seconds=time.perf_counter()-start,gpu_seconds=0))
    print('FINAL_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','final']);args=p.parse_args();globals()[args.command]()
