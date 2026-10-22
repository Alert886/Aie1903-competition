"""CPU model causal boundaries, stochastic streams and small-batch learning."""
import dataclasses
from pathlib import Path
import tempfile
import numpy as np
import torch
import runner as r


def equal_gradients(a,b):
    for x,y in zip(a,b):
        assert (x is None)==(y is None)
        if x is not None:assert torch.equal(x,y)


def main():
    r.acc.runtime(42)
    data,changed=r.acc.Data(),r.acc.Data()
    changed.values[720:]=changed.values[720:][::-1]*19+7
    config=r.cfg(42)
    bank=r.acc.Bank(data,720,config,'cpu')
    poison=r.acc.Bank(changed,720,config,'cpu')
    for name in ['z','raw','enc','mu','sd','base','globalstats','hw']:
        torch.testing.assert_close(getattr(bank,name),getattr(poison,name),rtol=0,atol=0)
    assert bank.scales==poison.scales
    n=len(bank.origins)-1
    a,b=torch.tensor([0,n-3]),torch.tensor([1,n-1])
    batches=[bank.batch(a),bank.batch(b)]
    for indices,batch in zip([a,b],batches):
        absolute=bank.os[indices,None]+torch.arange(289)[None]
        assert (absolute[batch['mask'][:,0]]<720).all()
    r.acc.runtime(42)
    model=r.Model(config).train()
    initial=r.tensor_hash(model.state_dict().values())
    params=list(model.parameters())
    mainloss,auxloss,stats,rng=r.objective(model,bank,a,b,42,1)
    ge=torch.autograd.grad(mainloss,params,retain_graph=True)
    ga=torch.autograd.grad(auxloss,params,allow_unused=True)
    assert all(torch.isfinite(x).all() for x in [*ge,*ga] if x is not None)
    altered=[]
    for batch in batches:
        mask=batch['mask'].expand_as(batch['target'])
        altered.append({**batch,
            'target':torch.where(mask,batch['target'],torch.full_like(batch['target'],17.)),
            'y':torch.where(mask,batch['y'],torch.full_like(batch['y'],9e6))})
    main2,aux2,stats2,rng2=r.objective(model,bank,a,b,42,1,override=altered)
    ge2=torch.autograd.grad(main2,params,retain_graph=True)
    ga2=torch.autograd.grad(aux2,params,allow_unused=True)
    assert rng==rng2 and stats==stats2 and torch.equal(mainloss,main2) and torch.equal(auxloss,aux2)
    equal_gradients(ge,ge2);equal_gradients(ga,ga2)
    main3,aux3,_,_=r.objective(model,poison,a,b,42,1)
    assert torch.equal(mainloss,main3) and torch.equal(auxloss,aux3)
    # Matched recipes have identical initial state, sampling and dropout/noise seeds.
    r.acc.runtime(42)
    replica=r.Model(config).train()
    assert r.tensor_hash(replica.state_dict().values())==initial
    rm,ra,rs,rr=r.objective(replica,bank,a,b,42,1)
    assert torch.equal(rm,mainloss) and torch.equal(ra,auxloss) and rs==stats and rr==rng
    g1=torch.Generator().manual_seed(42*100000+720)
    g2=torch.Generator().manual_seed(42*100000+720)
    for _ in range(250):
        for x,y in zip(r.draw(bank,g1),r.draw(bank,g2)):assert torch.equal(x,y)
    pred=r.acc.infer(model,bank)
    np.testing.assert_array_equal(pred,r.acc.infer(model,poison))
    # Inference ignores random seed and uses posterior mean memory.
    model.set_noise_seed(999)
    np.testing.assert_array_equal(pred,r.acc.infer(model,bank))
    with tempfile.TemporaryDirectory(prefix='bottleneck-cpu-') as temp:
        file=Path(temp)/'model.pt'
        torch.save(model.state_dict(),file)
        replica.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        np.testing.assert_array_equal(pred,r.acc.infer(replica,bank))
    np.testing.assert_array_equal(r.acc.seasonal(data.values,720)[0],r.acc.seasonal(data.values,720)[288])
    assert batches[0]['mask'][0,0,288]
    diagnostic_cfg=dataclasses.replace(config,dropout=0.)
    tiny=r.Model(diagnostic_cfg).train()
    opt=torch.optim.AdamW(tiny.parameters(),lr=.001)
    batch=bank.batch(torch.tensor([0]))
    tiny.set_noise_seed(73)
    first=float(r.acc.loss(tiny(batch),batch,diagnostic_cfg,bank.scales).detach())
    for _ in range(12):
        tiny.train();tiny.set_noise_seed(73)
        opt.zero_grad(set_to_none=True)
        out=tiny(batch)
        v=r.acc.loss(out,batch,diagnostic_cfg,bank.scales)
        (v+.001*out['latent_kl']).backward()
        torch.nn.utils.clip_grad_norm_(tiny.parameters(),1.)
        opt.step()
    tiny.set_noise_seed(73)
    last=float(r.acc.loss(tiny(batch),batch,diagnostic_cfg,bank.scales).detach())
    assert last<first
    _,gradient_stats=r.combine_gradients(ge,ga,.001)
    report=dict(passed=True,device='cpu',GPU_used=False,DEV_scoring=False,CONF_scoring=False,
        bottleneck_checks_sha256=r.sha(r.ROOT/'runs/bottleneck_cpu_checks.json'),
        prefix_tensors_scales_loss_predictions_exact=True,placeholder_losses_gradients_exact=True,
        partial_label_boundaries_checked=True,step289_causal_seasonal=True,step289_main_supervision=True,
        matched_initialization=True,matched_sampler_draws=250,matched_dropout_and_epsilon_rng=True,
        finite_model_gradients=True,unused_KL_gradients=sum(g is None for g in ga),
        reload_exact=True,mean_inference_noise_seed_independent=True,
        auxiliary_gradient_stats=gradient_stats,latent_initial_stats=stats,
        small_batch_learning=dict(initial=first,final=last,updates=12,dropout=0.,diagnostic_only=True),
        sources={f:r.sha(r.ROOT/f) for f in ['runner.py','memory_bottleneck.py','checks.py']})
    r.write(r.ROOT/'runs/cpu_checks.json',report)
    print(report)


if __name__=='__main__':main()
