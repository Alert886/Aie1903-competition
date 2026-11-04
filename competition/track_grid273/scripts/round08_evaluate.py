"""MAPE-only selection, with all five metrics retained for transparency."""
import argparse
from common import *
from round08_mape import OUT,ORIGINS,STEPS

p=argparse.ArgumentParser();p.add_argument('--seeds',default='42');p.add_argument('--arms',default='mape_direct,weighted_log');p.add_argument('--steps',default='250,750,1500');p.add_argument('--schedule-only',action='store_true');p.add_argument('--aggregate',choices=['arithmetic','geometric','median'],default='arithmetic');args=p.parse_args()
seeds=list(map(int,args.seeds.split(',')));d=Data();predictions={};metadata={};rows=[]
def pool(arrays):
    a=np.stack(arrays)
    if args.aggregate=='geometric':return np.exp(np.log(a.clip(1e-12)).mean(0))
    if args.aggregate=='median':return np.median(a,axis=0)
    return a.mean(0)
refdir=RUN/'round07_matched_20261102/selected';refs={o:np.load(refdir/f'prediction_{o}.npy') for o in ORIGINS}
def add(name,ps,**extra):
    scores=[evaluate(d,o,ps[o]) for o in ORIGINS];comparison=compare(scores,[evaluate(d,o,refs[o]) for o in ORIGINS])
    mape=np.array([s['MAPE'] for s in scores]);refmape=np.array([evaluate(d,o,refs[o])['MAPE'] for o in ORIGINS])
    row=dict(name=name,mean_mape=float(mape.mean()),max_mape=float(mape.max()),mape_fold_wins=int((mape<refmape).sum()),
        mean_relative_mape_improvement=float(100*(1-(mape/refmape).mean())),scores=[dict(origin=o,**s) for o,s in zip(ORIGINS,scores)],
        five_metric_comparison=comparison,**extra)
    predictions[name]=ps;metadata[name]=extra;rows.append(row)
add('zero',{o:np.zeros((289,CELLS)) for o in ORIGINS},family='sanity_baseline')
for r in read(OUT/'statistics/summary.json')['rows']:
    name='statistics/'+r['name'];add(name,{o:np.load(OUT/name/f'prediction_{o}.npy') for o in ORIGINS},family='statistics',radius=r['radius'],prior=r['prior'])
for arm in args.arms.split(','):
    for step in ([] if args.schedule_only else map(int,args.steps.split(','))):
        name=f'lstm/{arm}_{step}_'+('_'.join(map(str,seeds)))
        add(name,{o:pool([np.load(OUT/'lstm'/arm/f's{s}'/str(o)/f'prediction{step}.npy') for s in seeds]) for o in ORIGINS},family='lstm',arm=arm,step=step,seeds=seeds,aggregate=args.aggregate)
    if set([250,1500]).issubset(map(int,args.steps.split(','))):
        # Follow-up to the observed early-fold overfitting; a single size rule,
        # not separate hand-picked checkpoints for individual validation folds.
        schedule={o:250 if o<1008 else 1500 for o in ORIGINS+[1728]}
        name=f'lstm/{arm}_data_scaled_'+('_'.join(map(str,seeds)))
        add(name,{o:pool([np.load(OUT/'lstm'/arm/f's{s}'/str(o)/f'prediction{schedule[o]}.npy') for s in seeds]) for o in ORIGINS},family='lstm',arm=arm,step='data_scaled',seeds=seeds,schedule=schedule,aggregate=args.aggregate)
best_stat=min([r for r in rows if r['family']=='statistics'],key=lambda r:r['mean_mape'])
best_lstm=min([r for r in rows if r['family']=='lstm'],key=lambda r:r['mean_mape'])
for weight in [.25,.5,.75]:
    a=best_lstm['name'];b=best_stat['name'];add(f'blend_lstm_{weight}',{o:weight*predictions[a][o]+(1-weight)*predictions[b][o] for o in ORIGINS},family='blend',lstm=a,statistics=b,weight=weight)
suffix='' if args.aggregate=='arithmetic' else '_'+args.aggregate
rows.sort(key=lambda r:(r['mean_mape'],r['max_mape']));folder=OUT/'evaluation'/(f'{args.seeds}_{args.arms.replace(",","_")}_{args.steps.replace(",","_")}'+suffix);folder.mkdir(parents=True,exist_ok=True)
for r in rows:
    print('MAPE_RANK',r['name'],r['mean_mape'],r['max_mape'],r['mean_relative_mape_improvement'],flush=True)
result=dict(rows=rows,best=rows[0],best_lstm=best_lstm,best_statistics=best_stat,exposed_history=True,official_score=None,reference='Round07 selected pure LSTM')
write(folder/'summary.json',result)
for o,pred in predictions[rows[0]['name']].items():np.save(folder/f'best_{o}.npy',pred)
