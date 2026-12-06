"""Supplementary head/loss masking checks; no prediction scoring."""
import hashlib,json
import numpy as np
import torch
import mixup as m

a=m.a;m.validate();a.runtime();data=a.Data();origin=720
hashes={};results=[]
for cfg in m.configurations():
    a.runtime(cfg.seed);model=m.Model(cfg)
    h=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    if cfg.head in hashes:assert hashes[cfg.head]==h
    hashes[cfg.head]=h
    matrix,_=m.matrix(data.values[:origin],cfg.recipe,42,origin,1)
    bank=a.Bank(m.augmented(data,origin,matrix),origin,cfg,'cpu')
    b=bank.batch(torch.tensor([len(bank.origins)-2]))
    if cfg.recipe!='none':b['mix_matrix']=torch.tensor(matrix,dtype=torch.float32)
    model.eval();output=model(b)
    assert all(torch.isfinite(v).all() for v in output.values())
    if 'quantiles' in output:assert torch.all(output['quantiles'].diff(dim=-1)>=0)
    if 'sigma' in output:assert torch.all(output['sigma']>0)
    v=a.loss(output,b,cfg,bank.scales);v.backward();assert torch.isfinite(v)
    assert model.network.head[-1].weight.grad is not None and torch.isfinite(model.network.head[-1].weight.grad).all()
    changed={k:x.clone() for k,x in b.items()};hidden=~b['mask'].expand_as(b['y'])
    changed['y'][hidden]*=7;changed['target'][hidden]+=.2
    torch.testing.assert_close(v,a.loss(output,changed,cfg,bank.scales),rtol=0,atol=0)
    results.append({'name':cfg.name,'initial_state_sha256':h,'finite_head_loss_backward':True,
                    'unavailable_labels_do_not_affect_loss':True})
a.write_json(m.ROOT/'runs/cpu_extra_checks.json',{'sources':m.stamp(),'checker_sha256':a.sha(__file__),
    'checks':results,'same_head_initialization_identical_across_all_recipes':True,'no_dev_scoring_or_confirmation':True})
print(json.dumps({'head_recipe_checks':len(results),'passed':True}))
