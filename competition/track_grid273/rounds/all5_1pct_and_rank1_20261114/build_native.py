"""Build discrete mixtures from cached native quantiles without accessing labels."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / 'round66_grid273_sunday_protocol_20261104/gpu/foundation/fwd'
OUT = Path(__file__).resolve().parent
SPECS = [('toto1b','asinh_joint',.24),('toto1b','raw_joint',.16),
         ('timesfm','log',.14),('timesfm','asinh',.10),
         ('chronos','raw',.10),('chronos','log',.06),
         ('t0beta','asinh',.08),('t0gamma','asinh',.07),('timestral','asinh',.05)]

def mixture(origin):
    vals, weights = [], []
    for fam, trans, fw in SPECS:
        d = CACHE / fam / trans / str(origin)
        meta = json.loads((d/'complete.json').read_text())
        assert meta['max_observation'] < origin
        levels = np.array(meta['levels'])
        mass = np.diff(np.r_[0, (levels[1:]+levels[:-1])/2, 1])
        q = np.maximum.accumulate(np.maximum(np.load(d/'quantiles.npy'),0), axis=0)
        assert q.shape == (len(levels),289,273) and np.isfinite(q).all()
        vals.append(q); weights.append(mass*fw)
    q = np.concatenate(vals).astype(float)
    mass = np.concatenate(weights)[:,None,None]
    ix = q.argsort(axis=0)
    q = np.take_along_axis(q,ix,axis=0)
    mass = np.take_along_axis(np.broadcast_to(mass,q.shape),ix,axis=0)
    out = {'mean':(q*mass).sum(0)}
    for level in [.25,.5,.55,.6,.75]:
        ind = (np.cumsum(mass,axis=0) >= level).argmax(axis=0)
        out['q'+str(round(level*100))] = np.take_along_axis(q,ind[None],axis=0)[0]
    for c in [1,10000,100000]:
        w = np.where(q>=c,mass/np.maximum(q,1),0)
        cum = w.cumsum(0); ind = (cum>=cum[-1][None]/2).argmax(0)
        out['b'+str(c)] = np.where(cum[-1]>0,np.take_along_axis(q,ind[None],axis=0)[0],out['q50'])
        out['p'+str(c)] = (mass*(q>=c)).sum(0)
    return out

if __name__ == '__main__':
    out = {}
    for o in [625,861,1150,1439,1728]:
        for k,v in mixture(o).items(): out[f'{k}_{o}'] = v.astype(np.float32)
        print('native mixture ready',o,flush=True)
    np.savez_compressed(OUT/'native_mixture.npz',**out)
