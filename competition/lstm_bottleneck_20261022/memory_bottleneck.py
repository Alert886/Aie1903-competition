"""Pure stochastic historical-memory bottleneck, built on the frozen LSTM.

Only the memory keys/values are compressed. The original seasonal/query
features bypass this channel and are intentionally unchanged.
"""
from pathlib import Path
import sys
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'lstm_accuracy_next'))
import accuracy as acc


def gaussian_kl(mu,log_sigma):
    """Nats: sum32 latent coordinates, mean all windows/cells/memory tokens."""
    return .5*(mu.square()+torch.exp(2*log_sigma)-1-2*log_sigma).sum(-1).mean()


def local_noise(shape,device,dtype,seed):
    generator=torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape,device=device,dtype=dtype,generator=generator)


class MemoryBottleneckAttention(nn.Module):
    def __init__(self,attention,width=128,latent=32):
        super().__init__()
        self.original=attention
        self.norm=nn.LayerNorm(width,elementwise_affine=False)
        self.mu=nn.Linear(width,latent)
        self.log_sigma=nn.Linear(width,latent)
        self.up=nn.Linear(latent,width)
        nn.init.orthogonal_(self.mu.weight)
        nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.log_sigma.weight)
        nn.init.constant_(self.log_sigma.bias,float(torch.tensor(.1).log()))
        with torch.no_grad():self.up.weight.copy_(self.mu.weight.T)
        nn.init.zeros_(self.up.bias)
        self.noise_seed=None
        self.last_kl=None
        self.last_stats=None

    def forward(self,query,key,value,**kwargs):
        assert key is value,'Registered encoder uses identical memory keys and values'
        memory=self.norm(key)
        mu=self.mu(memory)
        log_sigma=self.log_sigma(memory).clamp(-6,1)
        sigma=log_sigma.exp()
        if self.training:
            assert self.noise_seed is not None,'Training noise seed must be explicitly supplied'
            z=mu+sigma*local_noise(mu.shape,mu.device,mu.dtype,self.noise_seed)
        else:
            z=mu
        self.last_kl=gaussian_kl(mu,log_sigma)
        with torch.no_grad():
            variance=mu.flatten(0,-2).var(0,unbiased=False)
            self.last_stats=dict(sigma_mean=float(sigma.mean()),sigma_min=float(sigma.min()),sigma_max=float(sigma.max()),
                active_latent_dimensions=int((variance>1e-3).sum()),latent_mu_variance=float(variance.mean()))
        compressed=self.up(z)
        return self.original(query,compressed,compressed,**kwargs)


class Model(acc.Model):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.attention=MemoryBottleneckAttention(self.attention,cfg.width,32)

    def set_noise_seed(self,seed):
        self.attention.noise_seed=seed

    def forward(self,batch):
        out=super().forward(batch)
        out['latent_kl']=self.attention.last_kl
        out['latent_stats']=self.attention.last_stats
        return out


def combine_gradients(main,kl,beta):
    assert len(main)==len(kl)
    kl=[torch.zeros_like(g) if k is None else k for g,k in zip(main,kl)]
    mixed=[g+beta*k for g,k in zip(main,kl)]
    en=sum(g.detach().double().square().sum() for g in main).sqrt()
    kn=sum(k.detach().double().square().sum() for k in kl).sqrt()
    return mixed,dict(main_norm=float(en),KL_norm=float(kn),beta=float(beta),
        auxiliary_ratio=float(beta*kn/(en+1e-12)))
