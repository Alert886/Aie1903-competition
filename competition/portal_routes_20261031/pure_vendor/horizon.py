import dataclasses,math,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import scratch_core as acc
from scratch_core import Bank as OriginalBank, Bank as PreviousBank, Config as PreviousConfig
from common import CELLS,THRESHOLDS,KEYS
GROUPS=[(0,96),(96,192),(192,289)]

def horizon_surrogates(out,batch,cfg,scales):
    """VJP proxies, NOT separately normalized segment losses.

    Point depends on location/sigma in the actual network. Taking independent
    output leaves first avoids double-counting those dependencies. Cotangents
    are detached first-order derivatives of the unchanged full scalar loss.
    """
    keys=['point','location','sigma']
    leaves={key:out[key].detach().requires_grad_() for key in keys}
    loss=acc.loss(leaves,batch,cfg,scales)
    cotangents=torch.autograd.grad(loss,[leaves[k] for k in keys])
    return [sum((out[key][...,start:end]*g[...,start:end]).sum()
                for key,g in zip(keys,cotangents)) for start,end in GROUPS]

def project_vectors(gradients,seed):
    """PCGrad on entire shared parameter vectors, with isolated local RNG."""
    generator=torch.Generator().manual_seed(seed)
    orders=[];projected=[]
    for i,original in enumerate(gradients):
        other=[j for j in range(len(gradients)) if j!=i]
        order=[other[j] for j in torch.randperm(len(other),generator=generator).tolist()]
        orders.append(order)
        current=original.clone()
        for j in order:
            reference=gradients[j]
            norm2=reference.double().square().sum()
            dot=(current.double()*reference.double()).sum()
            alpha=torch.where(norm2>1e-20,torch.minimum(dot,torch.zeros_like(dot))/(norm2+1e-12),torch.zeros_like(dot))
            current=current-alpha.to(current.dtype)*reference
        projected.append(current)
    return projected,orders

def combine_gradients(gradients,projection,seed):
    flats=[torch.cat([g.detach().reshape(-1) for g in task]) for task in gradients]
    corrected,orders=project_vectors(flats,seed)
    raw=sum(flats);adjusted=sum(corrected)
    selected=adjusted if projection else raw
    result=[];offset=0
    for reference in gradients[0]:
        size=reference.numel();result.append(selected[offset:offset+size].view_as(reference));offset+=size
    norms=[g.double().square().sum().sqrt() for g in flats]
    pairs=[(i,j) for i in range(3) for j in range(i+1,3)]
    active_pairs=[(i,j) for i,j in pairs if norms[i]>1e-10 and norms[j]>1e-10]
    negative=sum(float((flats[i].double()*flats[j].double()).sum()<0) for i,j in active_pairs)
    raw_norm=raw.double().square().sum().sqrt()
    stats=dict(gradient_norm=float(raw_norm),projected_norm=float(adjusted.double().square().sum().sqrt()),
        negative_pair_fraction=negative/max(len(active_pairs),1),
        projection_relative_change=float((adjusted-raw).double().square().sum().sqrt()/(raw_norm+1e-12)),
        active_tasks=sum(float(n>1e-10) for n in norms))
    return result,stats,orders
