"""Exploratory follow-up: load-conditional temporal levels plus recent bias."""
from round15_grid273 import *

def conditional_basis(d,aa,o,mode):
    a=aa[o];b=a['b'];base=block_mean(b,48);low=1/(1+(b/1e4)**2);high=1-1/(1+(b/1e5)**2);mid=1-low-high
    parts=[]
    for i in range(1,5):
        delta=b*((block_mean(a['p'][...,i],48)-base)/np.maximum(base,1)).clip(-.25,.25)
        parts += [delta*mask for mask in [low,mid,high]]
    if mode=='joint':
        raw,log=recent_bias(d,aa,o)
        for decay in [12,72,288]:parts.append(np.clip(np.broadcast_to(raw,b.shape),-.2*b,.2*b)*high*np.exp(-np.arange(289)[:,None]/decay))
    return np.stack(parts,-1)

def run_conditioned():
    d=Data();aa={o:load(o) for o in ALL};rows=[]
    for mode in ['conditional_level','joint']:
        zz={o:conditional_basis(d,aa,o,mode) for o in ALL}
        for penalty in [.001,.01,.1]:
            started=time.monotonic();ps={};records=[];name=f'{mode}_p{penalty}';folder=OUT/'conditioned'/name;folder.mkdir(parents=True,exist_ok=True)
            for o,a in aa.items():
                pack=mature(d,aa,zz,o)
                if pack is None:ps[o]=a['b'].copy();records.append(dict(origin=o,fit=False));continue
                beta,info=fit(pack,penalty);delta=zz[o]@beta;support=max(min(289,o-s) for s in ORIGINS if s<o);delta[support:]=0
                ps[o]=np.maximum(a['b']+delta,1);records.append(dict(origin=o,support=support,**info))
            for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
            row=dict(name=name,mode=mode,penalty=penalty,records=records,seconds=time.monotonic()-started,**assess(ps,aa),source=sha(__file__))
            write(folder/'result.json',row);rows.append(row);write(OUT/'conditioned.json',dict(rows=rows,complete=len(rows)==6,adaptive_followup=True))
            print('CONDITION15',name,row['comparison'],row['qualifies'],row['stable'],flush=True)

if __name__=='__main__':run_conditioned()
