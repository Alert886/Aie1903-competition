"""Feature-independent random mature-library PIT bagging; fixed five seeds."""
from pathlib import Path
import os,sys
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
sys.dont_write_bytecode=True
import numpy as np
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;PIT=P/'fusion_pit_20261020'
sys.path.insert(0,str(PIT));import pit_core as base
ev=base.ev;G=ev.BASE;TARGET=P/'accuracy_seed_next/runs/objective_blend/equal_average'
DEV=ev.DEV;CONF=ev.CONF;H=289;TOL=1e-8
sha=base.sha;read=base.read;write=base.write
SEEDS=[42,1903,2026,7,17];METHODS=['point_bag','distribution_bag','global_control']
MAIN=['point_bag','distribution_bag'];EXCLUDES=[None,0,1,2,3,4]
def guard():
    p=read(ROOT/'protocol.json');s=read(ROOT/'source_registration.json')
    assert sha(ROOT/'protocol.json')==s['protocol_sha256']
    for n,h in s['sources'].items():assert sha(P/n)==h,n
    for n,h in p['inputs'].items():assert sha(P/n)==h,n
    base.guard();assert p['data']==ev.Data().fingerprint;return p,s
def banks(n,o):
    assert n>=60
    # No retrieval ids, distances, query values or outcomes enter the random bank.
    return np.stack([np.array([np.random.default_rng(np.random.SeedSequence([seed,o,cell])).choice(n,60,replace=False)
                              for cell in range(217)]) for seed in SEEDS])
def build(o,values=None,persist=False):
    values=ev.Data().values if values is None else values
    u,events,origins,cells=base.library(o,values);q=base.native(o);ids=banks(len(origins),o)
    points=np.empty((5,H,217));pooled=np.empty((H,217));prior=np.empty((H,217))
    for cell in range(217):
        pv=base.inverse(q[:,cell],np.broadcast_to(base.PRIOR[:,None],(99,H)))
        pw=np.full_like(pv,1/99);prior[:,cell]=base.point(pv,pw,True)
        for s in range(5):
            selected=ids[s,cell];ww=base.inverse_multiplicity(events[selected]);ww/=ww.sum(0)
            vv=base.inverse(q[:,cell],u[selected])
            points[s,:,cell]=base.point(np.concatenate([pv,vv]),np.concatenate([.5*pw,.5*ww]),True)
        joined=ids[:,cell].reshape(-1)
        # Across all five banks, repeated (timestamp,cell) receives total mass one.
        ww=base.inverse_multiplicity(events[joined]);ww/=ww.sum(0)
        vv=base.inverse(q[:,cell],u[joined])
        pooled[:,cell]=base.point(np.concatenate([pv,vv]),np.concatenate([.5*pw,.5*ww]),True)
    np.testing.assert_array_equal(prior,ev.load(PIT/'runs/experts/prior_mape'/f'{o}.npy'))
    out=dict(point_bag=points.mean(0),distribution_bag=pooled,
             global_control=ev.load(PIT/'runs/experts/global_mape'/f'{o}.npy'))
    if persist:
        for name,arr in out.items():
            path=ROOT/'runs/experts'/name/f'{o}.npy';assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);np.save(path,arr)
        for seed,arr in zip(SEEDS,points):
            path=ROOT/'runs/seeds'/str(seed)/f'{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,arr)
        path=ROOT/'runs/banks'/f'{o}.npz';path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,indices=ids,origins=origins,cells=cells)
        write(path.with_suffix('.json'),dict(origin=o,seeds=SEEDS,memory_origins=base.memory_origins(o),
            bank_sha256=sha(path),selection='SeedSequence([seed,origin,cell]);uniform without replacement60; no feature/label routing',
            source_registration_sha256=sha(ROOT/'source_registration.json')))
    return out,points
def design(o,method,control=False):
    g=ev.load(G/f'{o}.npy')
    if control:return g,g[...,None]
    cal=ev.load(ROOT/'runs/experts'/method/f'{o}.npy')
    prior=ev.load(PIT/'runs/experts/prior_mape'/f'{o}.npy')
    return g,np.stack([np.clip(g/(g+1e6)*(cal-prior),-.5*g,.5*g),g],-1)
