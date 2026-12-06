"""Longer training and three-seed verification selected exclusively on DEV."""
import dataclasses
from common import *
import baseline
import pure_routes as pure

SEEDS=[42,1903,2026];STEPS=[100,250,500,1000]

def select():
    cfgs={c.name:c for c in pure.configurations()}
    cfgs.update({c.name:pure.Config(**dataclasses.asdict(c)) for c in baseline.configs()})
    rows=[*read(RUN/'baseline_screen.json'),*read(RUN/'pure_routes_screen.json')]
    rows.sort(key=lambda r:-r['gain_percent']);chosen=[]
    groups=[('overall',lambda c:True),('normal',lambda c:c.head=='normal' and c.kind!='shape'),
        ('point',lambda c:c.head=='point' and c.kind!='shape'),('mq',lambda c:c.head=='mq'),('shape',lambda c:c.kind=='shape')]
    for label,predicate in groups:
        r=next(r for r in rows if predicate(cfgs[r['route']]))
        if r['route'] not in [x['source_route'] for x in chosen]:
            c=dataclasses.replace(cfgs[r['route']],name='r2_'+r['route'])
            chosen.append(dict(group=label,source_route=r['route'],config=dataclasses.asdict(c),development_selection=r))
    registration=dict(track=TRACK,origins=DEV,seeds=SEEDS,steps=STEPS,candidates=chosen,
        confirmation_labels_read=False,selection='Best DEV mean ratio overall and per head/shape family; no seed selection')
    path=RUN/'pure_round2_selection.json'
    if path.exists():assert read(path)==registration
    else:write(path,registration)
    return registration

def main():
    selected=select();d=Data();refs=[evaluate(d,o,seasonal(d.values,o)) for o in DEV];rows=[]
    for item in selected['candidates']:
        for seed in SEEDS:
            c=pure.Config(**dict(item['config'],seed=seed))
            for origin in DEV:pure.train(c,origin,tuple(STEPS),'pure_round2')
        for step in STEPS:
            name=item['config']['name']+f'_step{step}';folder=RUN/'pure_finalists'/name;folder.mkdir(parents=True,exist_ok=True)
            predictions=[]
            for origin in DEV:
                p=np.mean([np.load(RUN/f'pure_round2/{item["config"]["name"]}/s{seed}/{origin}/prediction{step}.npy') for seed in SEEDS],axis=0)
                np.save(folder/f'{origin}.npy',p);predictions.append(p)
            row=dict(name=name,config=item['config'],step=step,seeds=SEEDS,predictions=str(folder.relative_to(ROOT)),
                **compare([evaluate(d,o,p) for o,p in zip(DEV,predictions)],refs));rows.append(row)
            print('ROUND2',TRACK,name,row['gain_percent'],row['metric_wins'],flush=True)
    rows.sort(key=lambda r:-r['gain_percent']);write(RUN/'pure_finalists.json',rows)

if __name__=='__main__':main()
