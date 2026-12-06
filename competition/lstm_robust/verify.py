from pathlib import Path
import json
import numpy as np
import torch
from research.common import ROOT,Data,write_json
from research.model import Config,Forecaster,loss_fn
from research.data import Bank
from research.train import infer
from step_experiment import train_steps,CappedBudget,snapshot,predpath,source_hash
from blend_ops import transform

def main():
    data=Data(); cfg=Config(name='smoke',hidden=64,layers=1,seasonal=False,partial_targets=True,stride=3,loss='pinball',lr=5e-5)
    with CappedBudget('verify') as budget:train_steps(data,cfg,720,[2],budget)
    saved=torch.load(snapshot(cfg,720,2),weights_only=True,map_location='cpu')
    model=Forecaster(cfg).cuda();model.load_state_dict(saved['state_dict']);model.eval()
    original=Bank(data,720,cfg,'cuda',saved['scaler'],True)
    actual=infer(model,original);np.testing.assert_array_equal(actual,np.load(predpath(cfg,720,2)))
    poisoned=Data();poisoned.values[720:]=1e20
    future=Bank(poisoned,720,cfg,'cuda',saved['scaler'],True)
    np.testing.assert_array_equal(actual,infer(model,future))
    b1=Bank(data,720,cfg,'cuda');b2=Bank(poisoned,720,cfg,'cuda')
    ix=torch.tensor([0,b1.size-1],device='cuda');x=b1.batch(ix);y=b2.batch(ix)
    for k in x:torch.testing.assert_close(x[k],y[k],rtol=0,atol=0)
    encoded=model(x).detach().requires_grad_(True);loss_fn(encoded,x,cfg,b1.scales).backward()
    assert torch.equal(encoded.grad[~x['mask']],torch.zeros_like(encoded.grad[~x['mask']]))
    f=np.arange(1,289*217+1,dtype=float).reshape(289,217);l=f*4
    for mode in ['log_ratio_clipped','level_log_ratio']:
        p=transform(f,l,mode,.2);assert np.isfinite(p).all() and (p>=0).all()
        assert np.max(np.abs(np.log1p(p)-np.log1p(f)))<=.2*np.log(1.5)+1e-12
        np.testing.assert_allclose(transform(f,f,mode,.2),f,rtol=1e-12)
    result={'gpu_reload_exact':True,'future_poison_no_effect_on_features_training_targets_or_prediction':True,
        'unknown_target_gradients_zero':True,'bounded_blend':True,'source_sha256':source_hash(),'prediction_shape':list(actual.shape)}
    write_json(ROOT/'runs/verification.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
