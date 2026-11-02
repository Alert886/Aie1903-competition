"""Do not calibrate clock phases absent from already-matured targets."""
from round16_grid273 import *

def supported_times(o):
    seen=[]
    for s in ORIGINS:
        if s>=o:continue
        times=np.arange(s,min(s+289,o));seen.extend(times[times>=o-1152])
    return np.isin((o+np.arange(289))%288,np.array(seen,dtype=int)%288)

def run_support():
    aa={o:load(o) for o in ALL};rows=[]
    for parent in read(OUT/'screen.json')['rows']:
        ps={};name=parent['name']+'_clock_support';folder=OUT/'support'/name;folder.mkdir(parents=True,exist_ok=True)
        for o,a in aa.items():
            old=np.load(OUT/'runs'/parent['name']/f'prediction_{o}.npy');mask=supported_times(o)
            p=np.where(mask[:,None],old,a['b']);ps[o]=p;np.save(folder/f'prediction_{o}.npy',p)
        row=dict(name=name,parent=parent['name'],mode=parent['mode'],objective=parent['objective'],penalty=parent['penalty'],**assess(ps,aa),source=sha(__file__))
        write(folder/'result.json',row);rows.append(row);print('SUPPORT16',name,row['comparison'],row['all_five'],row['stable'],flush=True)
    write(OUT/'support.json',dict(rows=rows,adaptive_followup=True))

if __name__=='__main__':run_support()
