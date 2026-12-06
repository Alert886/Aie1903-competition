"""Inspect completed development forecasts under the updated four-metric guardrail."""
from support import *


def candidates():
    tree=ROOT/'runs/trees'
    if all((tree/f'{o}/complete.json').exists() for o in DEV):
        for n in read_json(tree/f'{DEV[0]}/complete.json')['models']:
            yield 'tree',n,{o:np.load(tree/f'{o}/{n}.npy') for o in DEV}
    for folder in sorted((ROOT/'runs/neural').glob('*')):
        for step in [100,300,600]:
            paths={o:folder/f'seed42/{o}/prediction{step:04}.npy' for o in DEV}
            if all(p.exists() for p in paths.values()):
                yield 'neural',folder.name+f'@{step}',{o:np.load(p) for o,p in paths.items()}


def bounded(base,pred):return np.expm1(np.log1p(base)+np.clip(np.log1p(pred)-np.log1p(base),-np.log(1.5),np.log(1.5)))


def main():
    rows=[]
    for family,name,ps in candidates():
        pure=evaluate(ps)
        for w in [.025,.05,.1,.2,.4,.6]:
            r=evaluate({o:current(o)+w*(bounded(current(o),ps[o])-current(o)) for o in DEV})
            r.update(family=family,name=name,weight=w,pure_mean_ratio=pure['mean_ratio']);rows.append(r)
    rows.sort(key=rank);write_json(ROOT/'runs/screen.json',rows)
    print('CANDIDATES',len(rows),'PASS',sum(r['strict_pass'] for r in rows),flush=True)
    for r in rows[:12]:print(r['name'],r['weight'],round(100*(1-r['mean_ratio']),5),r['strict_pass'],[f['wins'] for f in r['folds']],flush=True)


if __name__=='__main__':main()
