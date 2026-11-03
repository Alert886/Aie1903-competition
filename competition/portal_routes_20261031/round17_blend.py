"""Exploratory fixed shrinkage grid; selection uses already-exposed dev folds."""
from round17_specialists import *

def main():
    d=Data();out=OUT/'shrinkage';out.mkdir(exist_ok=True);refs={o:load(o) for o in ALL}
    for task in TASKS[:5]:
        key=KEY[task];base={o:refs[o]['m_best' if task=='mape' else 'b'] for o in ALL};floor=FLOORS[task]
        paths=list((OUT/'lstm'/task).glob('*/result.json'))+list((OUT/'trees').glob(task+'_*/result.json'))+list((OUT/'specialist_gate').glob(task+'_*/result.json'))
        best=None;rows=[];chosen=None
        for file in paths:
            member={o:np.load(file.parent/f'prediction_{o}.npy') for o in ALL}
            for alpha in [.05,.1,.25,.5]:
                for space in ['linear','log']:
                    ps={o:np.maximum((1-alpha)*base[o]+alpha*member[o] if space=='linear' else np.expm1((1-alpha)*np.log1p(base[o])+alpha*np.log1p(member[o])),floor) for o in ALL}
                    scores=[evaluate(d,o,ps[o]) for o in ORIGINS];mean=float(np.mean([s[key] for s in scores]))
                    row=dict(member=file.parent.relative_to(OUT).as_posix(),alpha=alpha,space=space,mean_target=mean)
                    rows.append(row)
                    if best is None or mean<best['mean_target']:best=row;chosen=ps
        if best is None:continue
        folder=out/task;folder.mkdir(exist_ok=True)
        for o,p in chosen.items():np.save(folder/f'prediction_{o}.npy',p)
        write(folder/'result.json',dict(task=task,config=best,grid=rows,selection='exploratory hyperparameter choice on six exposed folds; NOT nested validation',**assess(chosen)))
        print('SHRINKAGE17',task,best,flush=True)

if __name__=='__main__':main()
