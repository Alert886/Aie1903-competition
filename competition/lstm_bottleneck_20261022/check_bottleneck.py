"""Synthetic CPU tests; no experiment scores or GPU access."""
import json
from pathlib import Path
import torch
from memory_bottleneck import gaussian_kl, local_noise, combine_gradients


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    mu=torch.randn(3,5,32,dtype=torch.float64,requires_grad=True)
    logs=(torch.randn(3,5,32,dtype=torch.float64)*.1-1).requires_grad_()
    expected=torch.distributions.kl_divergence(
        torch.distributions.Normal(mu,logs.exp()),
        torch.distributions.Normal(torch.zeros_like(mu),torch.ones_like(mu))).sum(-1).mean()
    actual=gaussian_kl(mu,logs)
    torch.testing.assert_close(actual,expected,rtol=1e-14,atol=1e-14)
    gradients=torch.autograd.grad(actual,[mu,logs])
    assert all(torch.isfinite(g).all() for g in gradients)
    before=torch.random.get_rng_state().clone()
    a=local_noise((3,5,32),torch.device('cpu'),torch.float64,1927)
    b=local_noise((3,5,32),torch.device('cpu'),torch.float64,1927)
    assert torch.equal(a,b) and torch.equal(before,torch.random.get_rng_state())
    # An unused auxiliary parameter gradient contributes exactly zero.
    ge=[torch.randn(4,dtype=torch.float64),torch.randn(2,dtype=torch.float64)]
    gk=[None,torch.randn(2,dtype=torch.float64)]
    zero,_=combine_gradients(ge,gk,0.)
    nonzero,_=combine_gradients(ge,gk,.001)
    assert all(torch.equal(x,y) for x,y in zip(zero,ge))
    assert torch.equal(nonzero[0],ge[0])
    torch.testing.assert_close(nonzero[1],ge[1]+.001*gk[1],rtol=0,atol=0)
    p=[torch.nn.Parameter(torch.randn_like(x)) for x in ge]
    q=[torch.nn.Parameter(x.detach().clone()) for x in p]
    op=torch.optim.AdamW(p,lr=1e-4,weight_decay=.01)
    oq=torch.optim.AdamW(q,lr=1e-4,weight_decay=.01)
    for x,y,g,z in zip(p,q,ge,zero):x.grad=g.clone();y.grad=z.clone()
    torch.nn.utils.clip_grad_norm_(p,1.);torch.nn.utils.clip_grad_norm_(q,1.)
    op.step();oq.step()
    assert all(torch.equal(x,y) for x,y in zip(p,q))
    report=dict(passed=True,device='cpu',GPU_used=False,DEV_scoring=False,
        KL_reference='torch.distributions.kl_divergence Normal to standard Normal',
        KL_max_abs=float(abs(actual-expected).detach()),finite_KL_gradients=True,
        local_noise_repeat_exact=True,local_noise_global_RNG_unchanged=True,
        unused_auxiliary_gradients_zero=True,beta0_AdamW_update_exact=True)
    root=Path(__file__).resolve().parent
    (root/'runs').mkdir(exist_ok=True)
    (root/'runs/bottleneck_cpu_checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(report)


if __name__=='__main__':main()
