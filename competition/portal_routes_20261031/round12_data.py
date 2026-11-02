"""Frozen five-expert pools for a fair convex-gating comparison."""
from common import *
import argparse

OUT=ROOT.parent/'round12_gate_20261102'/TRACK
ORIGINS=[576,720,864,1008,1152,1439]
ALL=ORIGINS+[1728]
NAMES=['current_fusion','chronos_log','timesfm_log','toto','pure_lstm']

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def feature(d,o,p):
    b=p[...,0];v=d.values[:o];normalizer=np.log1p(THRESHOLDS[1]);shape=b.shape
    x=[np.log1p(p[...,i])/normalizer for i in range(5)]
    x += [((np.log1p(p[...,i])-np.log1p(b))/4).clip(-2,2) for i in range(1,5)]
    x += [np.broadcast_to(d.clock[o:o+289,j,None],shape) for j in range(2)]
    h=np.arange(289)[:,None]/288;x += [np.broadcast_to(h,shape),np.broadcast_to(h*h,shape)]
    for n in [12,72,288]:
        recent=v[-n:]
        for stat in [np.log1p(recent.mean(0))/normalizer,np.log1p(recent.std(0))/normalizer,(recent==0).mean(0)]:x.append(np.broadcast_to(stat,shape))
    season=seasonal(v,o);x += [np.log1p(season)/normalizer,((np.log1p(season)-np.log1p(b))/4).clip(-2,2)]
    network=v[-288:].mean(1);x += [np.full(shape,np.log1p(network.mean())/normalizer),np.full(shape,np.log1p(network.std())/normalizer)]
    return np.stack(x,-1).clip(-10,10).astype(np.float32)

def mature(d,aa,o):
    pp=[];xx=[];yy=[];tt=[];gg=[]
    for s in ORIGINS:
        if s>=o:continue
        n=min(289,o-s);pp.append(aa[s]['p'][:n]);xx.append(aa[s]['x'][:n]);yy.append(d.values[s:s+n]);tt.extend(range(s,s+n));gg.extend([s]*n)
    if not tt:return None
    assert max(tt)<o
    return dict(p=np.concatenate(pp),x=np.concatenate(xx),y=np.concatenate(yy),times=np.array(tt),groups=np.array(gg))

def assess(ps):
    d=Data();ss=[evaluate(d,o,ps[o]) for o in ORIGINS];rr=[evaluate(d,o,load(o)['p'][...,0]) for o in ORIGINS];c=compare(ss,rr)
    rawwins=int(sum(np.mean([s[k] for s in ss])<np.mean([r[k] for r in rr]) for k in KEYS))
    return dict(comparison=c,raw_metric_wins=rawwins,qualifies=qualifies(c,6) and rawwins>=4,
        all_five=qualifies(c,6) and rawwins==5 and c['metric_wins']==5,scores=ss,
        mean_metrics={k:float(np.mean([s[k] for s in ss])) for k in KEYS})

def prepare():
    d=Data();(OUT/'prepared').mkdir(parents=True,exist_ok=True);records=[]
    for o in ALL:
        sources={}
        def get(label,path):
            p=Path(path);sources[label]=dict(path=p.relative_to(ROOT.parent).as_posix(),sha256=sha(p));return np.load(p)
        if TRACK=='cell30':
            b=get('base',ROOT.parent/f'round11_cell30_20261102/selected/prediction_{o}.npy')
            with np.load(ROOT.parent/f'round11_cell30_20261102/prepared/{o}.npz') as f:pure=f['pure'].copy();toto=f['toto'].copy()
            sources['pure_toto']=dict(path=f'round11_cell30_20261102/prepared/{o}.npz',sha256=sha(ROOT.parent/f'round11_cell30_20261102/prepared/{o}.npz'))
        else:
            b=get('base',ROOT.parent/f'round10_20261102/selected/full/prediction_{o}.npy')
            with np.load(ROOT.parent/f'round09_20261102/prepared/{o}.npz') as f:pure=f['p'].copy();toto=f['q'][4].copy()
            sources['pure_toto']=dict(path=f'round09_20261102/prepared/{o}.npz',sha256=sha(ROOT.parent/f'round09_20261102/prepared/{o}.npz'))
        chronos=get('chronos',RUN/f'round05_20261101/hybrid/chronos_log1p/quantiles_{o}.npy')[4]
        timesfm=get('timesfm',RUN/f'round05_20261101/hybrid/timesfm_log1p/quantiles_{o}.npy')[4]
        pool=np.stack([b,chronos,timesfm,toto,pure],-1);assert pool.shape==(289,CELLS,5) and np.isfinite(pool).all() and (pool>=0).all()
        x=feature(d,o,pool);changed=Data();changed.values[o:]=1e12;np.testing.assert_array_equal(x,feature(changed,o,pool))
        np.savez_compressed(OUT/'prepared'/f'{o}.npz',p=pool,x=x);records.append(dict(origin=o,sources=sources))
    write(OUT/'inputs.json',dict(track=TRACK,names=NAMES,records=records,data=d.fingerprint,feature_count=x.shape[-1],features_future_invariant=True,source=sha(__file__),exposed_history=True))
    rows=[]
    for kind,budget in [('equal',1.),('equal',.1)]:
        ps={o:load(o)['p'][...,0]*(1-budget)+budget*load(o)['p'].mean(-1) for o in ALL}
        rows.append(dict(name=f'{kind}_{budget}',**assess(ps)))
        folder=OUT/f'baselines/{kind}_{budget}';folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
    for i,name in enumerate(NAMES):rows.append(dict(name=name,**assess({o:load(o)['p'][...,i] for o in ALL})))
    write(OUT/'baselines.json',dict(rows=rows));print('PREPARED12',TRACK,flush=True)

if __name__=='__main__':prepare()
