"""Prefix, mask, horizon and learnability tests using raw data only."""
import argparse,dataclasses
from shapelevel import *

def verify(device):
    runtime();data=Data();rows=[];ROOT.joinpath('runs').mkdir(exist_ok=True)
    for expert in ['log','mean','gate']:
        cfg=Config(anchor='shrunk',expert=expert,smoothing=13);bank=Bank(data,576,cfg,device)
        changed=Data();changed.values[576:]*=101;other=Bank(changed,576,cfg,device)
        for attr in ['z','raw','enc','scale','mu','sd','base','globalstats','profile','deseason','level','anchor','level_features','rawscale']:
            torch.testing.assert_close(getattr(bank,attr),getattr(other,attr),rtol=0,atol=0)
        assert bank.scales==other.scales
        torch.testing.assert_close(bank.anchor[...,0],bank.anchor[...,288],rtol=0,atol=0)
        model=Model(cfg).to(device);b=bank.batch(torch.tensor([0],device=device))
        model.eval();first=float(loss(model(b),b,cfg,bank.scales).detach())
        late=bank.batch(torch.tensor([len(bank.origins)-2],device=device));hidden=~late['mask'].expand_as(late['y'])
        perturbed={k:v.clone() for k,v in late.items()};perturbed['y'][hidden]=1e9;perturbed['target'][hidden]=20
        out=model(late);torch.testing.assert_close(loss(out,late,cfg,bank.scales),loss(out,perturbed,cfg,bank.scales),rtol=0,atol=0)
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        for _ in range(150):
            model.train();opt.zero_grad();v=loss(model(b),b,cfg,bank.scales);v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        model.eval();last=float(loss(model(b),b,cfg,bank.scales).detach());assert last<first*.9,(expert,first,last)
        pred=infer(model,bank);np.testing.assert_array_equal(pred,infer(model,other))
        assert np.isfinite(pred).all() and (pred>=0).all()
        assert model(b)['shape_residual'].mean(-1).abs().max()<1e-6
        p=ROOT/f'runs/verify_{expert}_{device}.pt';torch.save(model.state_dict(),p)
        m2=Model(cfg).to(device);m2.load_state_dict(torch.load(p,map_location=device,weights_only=True));np.testing.assert_array_equal(pred,infer(m2,bank))
        rows.append({'expert':expert,'first':first,'last':last,'mask_invariant':True,'training_features_prefix_exact':True,'prediction_prefix_exact':True,'horizon289':True,'reload_exact':True,'centered_shape':True})
    write_json(ROOT/f'runs/verification_{device}.json',rows);print('VERIFIED',device,rows)
    write_json(ROOT/'configs.json',[dataclasses.asdict(c) for c in configurations()])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');a=p.parse_args()
    if a.device=='cuda':
        with Ledger():verify(a.device)
    else:verify(a.device)
