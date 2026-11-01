import dataclasses,math,numpy as np,torch
from torch import nn
from torch.nn import functional as F
import scratch_core as acc
from scratch_core import Bank as OriginalBank, Bank as PreviousBank, Config as PreviousConfig
from common import CELLS,THRESHOLDS,KEYS
base_loss=acc.loss

def group_reduce(value,visible):
    # Each window-cell sample is normalized by its own visible label count.
    count=visible.sum(-1);valid=count>0
    per_sample=(value*visible).sum(-1)/count.clamp_min(1)
    return (per_sample*valid).sum()/valid.sum().clamp_min(1)

def group_bias(relative,visible,scale):
    count=visible.sum(-1);valid=count>0
    mean=(relative*visible).sum(-1)/count.clamp_min(1)
    penalty=(mean/scale).square()
    return (penalty*valid).sum()/valid.sum().clamp_min(1)

def loss(out,b,cfg,scales):
    original=base_loss(out,b,cfg,scales)
    if cfg.loss_recipe=='control':return original
    pred=torch.expm1(out['point'].clamp(0,23));relative=(pred-b['y'])/b['y'].clamp_min(1)
    visible=b['mask'].expand_as(b['y'])
    groups=[visible & (b['y']>0) & (b['y']<THRESHOLDS[0]),visible & (b['y']>=THRESHOLDS[0]) & (b['y']<THRESHOLDS[1]),visible & (b['y']>=THRESHOLDS[1])]
    middle=groups[1]
    if 'asym040' in cfg.loss_recipe:cost=2*torch.maximum(.6*relative,-.4*relative)
    elif 'smooth' in cfg.loss_recipe or 'balanced' in cfg.loss_recipe:cost=torch.sqrt(relative.square()+.1**2)-.1
    else:cost=relative.abs()
    if 'balanced' in cfg.loss_recipe:
        terms=[];weights=[]
        for group,key in zip(groups,['group_low','group_mid','group_high']):
            terms.append(group_reduce(cost,group)/scales[key]);weights.append(group.any().to(relative.dtype))
        weights=torch.stack(weights);aux=(torch.stack(terms)*weights).sum()/weights.sum().clamp_min(1)
    else:aux=group_reduce(cost,middle)/scales['group_mid']
    return original+cfg.mid_weight*aux+cfg.bias_weight*group_bias(relative,middle,scales['group_mid'])
