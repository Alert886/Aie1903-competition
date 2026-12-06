"""Shared prefix-only information and metrics for active specialist gates."""
from round18_centered import ALL,ORIGINS,Data,ROOT,KEYS,inputs as old_inputs,write,read,sha,np,support
from round18_shape import transfer
from common import metrics,compare,csv,pd,qualifies

OUT=ROOT.parent/'round19_active_20261103'
TASKS=['rmse','mape','masked1e4','masked1e5']

def prepare():
    aa,pp=old_inputs();(OUT/'prepared').mkdir(parents=True,exist_ok=True)
    for o in ALL:
        b=np.load(ROOT.parent/f'round18_grid273_20261103/predictions/prediction_{o}.npy')
        np.savez_compressed(OUT/'prepared'/f'{o}.npz',b=b,b16=aa[o]['b'],q=aa[o]['q'],**{t:pp[o][t] for t in TASKS})

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def basis(a):
    b=a['b'];parts=[]
    for task in TASKS:
        center=np.maximum(b,1e4 if task=='masked1e4' else 1e5) if task.startswith('masked') else b
        parts.append(np.clip(np.log1p(a[task])-np.log1p(center),-1,1))
    for mode,task in [('time','masked1e4'),('network','mape')]:
        parts.append(np.clip(transfer(b,a[task],mode)/b,-1,1))
    return np.stack(parts,-1).astype('float32')

def features(d,o,a):
    b=a['b'];tile=lambda x:np.broadcast_to(x,b.shape);v=d.values[:o]
    x=[np.log1p(b)/14]
    x += [np.log1p(a[t])/14 for t in TASKS]
    x += [np.log1p(a['q'][i])/14 for i in [0,2,4,6,8]]
    for n in [72,288]:
        history=v[-n:];mean=history.mean(0)
        x += [tile(np.log1p(mean)/14),tile((history==0).mean(0)),tile(((history>0)&(history<100)).mean(0)),
              tile((history>=1e4).mean(0)),tile((history>=1e5).mean(0)),tile(np.log1p(history.std(0)/np.maximum(mean,1))/4)]
    x += [tile(d.clock[o:o+289,i,None]) for i in range(2)]
    x += [tile(np.arange(289)[:,None]/288),tile(np.arange(273)[None]/272)]
    return np.stack(x,-1).astype('float32')

def mature(d,aa,zz,xx,o):
    rows=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);tt=np.arange(s,s+n);take=tt>=o-1152
        if not take.any():continue
        rows.append((d.values[s:s+n][take],aa[s]['b'][:n][take],zz[s][:n][take],xx[s][:n][take],tt[take]))
    return None if not rows else dict(zip(['y','b','z','x','t'],[np.concatenate(v) for v in zip(*rows)]))

def assess(ps,aa):
    d=Data();ss=[metrics(d.values[o:o+289],ps[o]) for o in ORIGINS]
    r18=[metrics(d.values[o:o+289],aa[o]['b']) for o in ORIGINS]
    r16=[metrics(d.values[o:o+289],aa[o]['b16']) for o in ORIGINS]
    means=lambda scores:{k:float(np.mean([s[k] for s in scores])) for k in KEYS}
    raw=means(ss);c18=compare(ss,r18);c16=compare(ss,r16)
    ok=all(qualifies(c,6) and sum(raw[k]<means(ref)[k] for k in KEYS)>=4 for c,ref in [(c18,r18),(c16,r16)])
    return dict(scores=ss,mean_metrics=raw,vs_round18=c18,vs_round16=c16,qualifies=bool(ok))

def save(name,ps,aa,**metadata):
    folder=OUT/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
    for o,p in ps.items():assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0;np.save(folder/f'prediction_{o}.npy',p)
    row=dict(name=name,**metadata,**assess(ps,aa));write(folder/'result.json',row)
    print('RESULT19',name,'QUALIFY',row['qualifies'],'R18',row['vs_round18'],'R16',row['vs_round16']['gain_percent'],flush=True)
    return row

if __name__=='__main__':prepare()
