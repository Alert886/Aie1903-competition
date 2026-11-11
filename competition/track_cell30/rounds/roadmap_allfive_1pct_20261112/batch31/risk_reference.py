import torch

def risks(pred,y,w):
    error=(pred-y[...,None])/1e6;absolute=error.abs();ys=y/1e6
    masks=[y>0,y>0,y>0,y>=3e5,y>=1e6];values=[absolute,error.square(),absolute/ys.clamp_min(1e-6)[...,None],absolute/ys.clamp_min(1e-6)[...,None],absolute/ys.clamp_min(1e-6)[...,None]]
    return torch.stack([(value*(w*mask)[...,None]).sum((0,1))/(w*mask).sum().clamp_min(1e-20) for value,mask in zip(values,masks)],-1)
