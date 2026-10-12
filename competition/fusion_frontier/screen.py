"""Only the three registered development folds rank candidates."""
from common import *
def candidates():
    result=[]
    for family in ['ridge','tree','analog','tree_refine','direct_tree']:
        d=ROOT/f'runs/cpu/{family}'
        if not all((d/str(o)/'complete.json').exists() for o in DEV):continue
        names=read_json(d/str(DEV[0])/'complete.json')['models']
        for name in names:
            result.append((family,name,{o:np.load(d/str(o)/f'{name}.npy') for o in DEV}))
    d=ROOT/'runs/neural'
    if d.exists():
        for model in d.iterdir():
            for step in [200,600,1200]:
                if all((model/f'seed42/{o}/prediction{step}.npy').exists() for o in DEV):
                    result.append(('neural',f'{model.name}@{step}',{o:np.load(model/f'seed42/{o}/prediction{step}.npy') for o in DEV}))
    result.append(('lstm','previous_fixed300',{o:np.load(ROBUST/f'runs/final/lstm_{o}.npy') for o in DEV}))
    for step in [300,600]:
        result.append(('lstm_sqrt',f'previous_sqrt{step}',{o:np.load(ROBUST/f'runs/steps/sqrt_q40/seed42/{o}/prediction{step:04}.npy') for o in DEV}))
    for transform in ['raw','log']:
        if all((ROOT/f'runs/ttm/{transform}_{o}.npy').exists() for o in DEV):
            result.append(('ttm',f'ttm_{transform}',{o:np.load(ROOT/f'runs/ttm/{transform}_{o}.npy') for o in DEV}))
    return result

def main():
    data=Data();rows=[];sources={}
    for family,name,preds in candidates():
        sources[name]=preds
        for mode in PLAN['blend_modes']:
            for weight in PLAN['blend_weights']:
                mixed={o:blend(enhanced(o),preds[o],mode,weight) for o in DEV}
                row=evaluate(data,mixed,DEV);row['target_1pct']=bool(row['target_1pct']);row.update(family=family,name=name,mode=mode,weight=weight);rows.append(row)
    rows.sort(key=rank);write_json(ROOT/'runs/screening.json',rows)
    summary=[]
    for family in sorted({r['family'] for r in rows}):
        r=next(r for r in rows if r['family']==family)
        summary.append({k:r[k] for k in ['family','name','mode','weight','mean_ratio','strict_pass','target_1pct']})
    write_json(ROOT/'runs/family_summary.json',summary)
    print(summary)
    print('TOP',[(r['name'],r['mode'],r['weight'],round(100*(1-r['mean_ratio']),4),r['strict_pass']) for r in rows[:8]])
if __name__=='__main__':main()
