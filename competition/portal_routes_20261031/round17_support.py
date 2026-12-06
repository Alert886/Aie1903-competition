"""Uniform meta-learner horizon/clock support and past-validation fallback."""
from round17_specialists import *

def main():
    files=list((OUT/'specialist_gate').glob('*/result.json'))+list((OUT/'trees').glob('*/result.json'))
    for file in files:
        row=read(file);task=row['task'];floor=FLOORS[task]
        for inner_guard in ([False,True] if 'trees' in file.parts else [False]):
            ps={};changed=[]
            for o in ALL:
                a=load(o);anchor='m_best' if task=='mape' else 'b'
                if task=='mape' and row.get('names',[None])[0]=='old_mape_lstm':anchor='m'
                b=np.maximum(a[anchor],floor);p=np.load(file.parent/f'prediction_{o}.npy').copy()
                previous=[s for s in ORIGINS if s<o]
                if previous:
                    n=max(min(289,o-s) for s in previous)
                    clocks=np.unique(np.concatenate([np.arange(s,min(s+289,o)) for s in previous])%288)
                    support=(np.arange(289)<n)&np.isin((o+np.arange(289))%288,clocks)
                else:support=np.zeros(289,bool)
                if inner_guard:
                    record=next((r for r in row['records'] if r['origin']==o),None)
                    if record and record['chosen']['score']>=record['reference']:support[:]=False
                changed.append(dict(origin=o,unsupported=int((~support).sum()),delta_mean=float(abs(p[~support]-b[~support]).mean()) if (~support).any() else 0.))
                p[~support]=b[~support];ps[o]=p
            name=file.parent.relative_to(OUT).as_posix().replace('/','__')+('_guarded' if inner_guard else '')
            folder=OUT/'support'/name;folder.mkdir(parents=True,exist_ok=True)
            for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
            write(folder/'result.json',dict(task=task,parent=file.parent.relative_to(OUT).as_posix(),horizon_support=True,
                  past_validation_guard=inner_guard,records=changed,source=sha(__file__),exploratory_added_after_initial_results=True,**assess(ps)))
    print('SUPPORT_COMPLETE',len(files),flush=True)

if __name__=='__main__':main()
