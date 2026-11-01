import copy
RECIPES=["none","random02","similar02","similar08"]
import dataclasses,math,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import scratch_core as acc
from scratch_core import Bank as OriginalBank, Bank as PreviousBank, Config as PreviousConfig
from common import CELLS,THRESHOLDS,KEYS
def matrix(raw,recipe,seed,origin,panel):
    """A symmetric row-stochastic pairing matrix fit on one fold's prefix only."""
    assert recipe in RECIPES and raw.shape==(origin,CELLS)
    m=np.eye(CELLS,dtype=np.float64)
    if recipe=='none' or panel==0:return m,[]
    pairing=np.random.default_rng(seed*100000+origin*10+panel)
    coefficient=np.random.default_rng(seed*1000000+origin*100+panel)
    alpha=.8 if recipe=='similar08' else .2
    lambdas=coefficient.beta(alpha,alpha,CELLS//2);lambdas=np.maximum(lambdas,1-lambdas)
    z=np.log1p(raw);z=(z-z.mean(0))/np.maximum(z.std(0),1e-8)
    corr=np.clip(z.T@z/origin,-1,1)
    level=np.log(np.maximum(np.median(raw,axis=0),1.))
    distance=1-corr+np.square((level[:,None]-level[None,:])/np.log(2.))
    order=pairing.permutation(CELLS);unused=set(range(CELLS));pairs=[]
    for i in order:
        i=int(i)
        if i not in unused:continue
        unused.remove(i)
        candidates=np.array(sorted(unused),dtype=int)
        if recipe.startswith('similar'):
            candidates=candidates[(np.abs(level[candidates]-level[i])<=np.log(2.))&(corr[i,candidates]>=.5)]
            candidates=candidates[np.argsort(distance[i,candidates],kind='stable')[:8]]
        if not len(candidates):continue
        j=int(pairing.choice(candidates));unused.remove(j)
        lam=float(lambdas[len(pairs)])
        m[i,i]=m[j,j]=lam;m[i,j]=m[j,i]=1-lam
        pairs.append({'i':i,'j':j,'lambda':lam,'prefix_log_correlation':float(corr[i,j]),
                      'prefix_median_ratio':float(np.exp(level[i]-level[j]))})
    assert np.allclose(m.sum(0),1) and np.allclose(m.sum(1),1) and (m>=0).all()
    return m,pairs

def augmented(data,origin,m):
    # Drop all future values from this training view, rather than carrying them.
    result=copy.copy(data);result.values=data.values[:origin]@m.T
    np.testing.assert_allclose(result.values.sum(1),data.values[:origin].sum(1),rtol=1e-13)
    return result
