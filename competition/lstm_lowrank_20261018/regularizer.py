"""Prototype spatial residual energy; no training runner or scoring entry point."""
import numpy as np
import torch


def history_basis(raw_history,rank=8):
    # Standardize memory layout as well as dtype: column/row-major reductions
    # can otherwise differ at float64 round-off despite identical raw values.
    raw=np.array(raw_history,dtype=np.float64,order='C',copy=True)
    assert raw.shape==(288,217) and np.isfinite(raw).all() and (raw>0).all()
    encoded=np.log1p(raw);scale=np.maximum(encoded.std(0),.1)
    z=(encoded-encoded.mean(0))/scale
    _,_,vt=np.linalg.svd(z,full_matrices=False)
    return vt[:rank].T.copy(),scale.copy()


def penalty(location,center,scale,weight,basis,kind):
    """B,C,H locations, B,C scales, B,1,H mask/weights, B,C,K basis."""
    assert kind in ['none','isotropic','orthogonal']
    if kind=='none':return location.sum()*0
    r=(location-center)/scale[...,None]
    dimensions=r.shape[1]
    if kind=='orthogonal':
        r=r-basis@(basis.transpose(1,2)@r)
        dimensions-=basis.shape[-1]
    return (r.square()*weight).sum()/(dimensions*weight.sum().clamp_min(1))


def combined(original,regularization,strength):
    # Preserve the exact old objective path at lambda=0, including signed zero.
    return original if strength==0 else original+strength*regularization
