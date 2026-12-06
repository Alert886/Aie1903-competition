"""Pure random-initialized LSTM: SAM and fixed weight-trajectory averages."""
import argparse,copy,dataclasses,gc,hashlib,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'lstm_accuracy_next'))
import accuracy as a

DEV=[720,864,1008];CONF=[576,1152,1439];ALL=[576,720,864,1008,1152,1439,1728]
SEEDS=[42,1903,2026];STEPS=[100,600];READOUTS=['raw','ema98','swa50'];EPS=1e-8


@dataclasses.dataclass
class Config(a.Config):
    optimizer_kind:str='adamw'
    rho:float=0.
    diagnostic_only:bool=False


def configurations():
    result=[]
    for head in ['normal','mq']:
        for method,rho in [('adamw',0.),('sam002',.02),('sam005',.05),('adamw2x',0.)]:
            result.append(Config(name=f'{head}_{method}',head=head,prior=.5,peers=True,
                optimizer_kind=method,rho=rho,diagnostic_only=method=='adamw2x'))
    return result


def stamp():
    files=[ROOT/'flatness.py',ROOT/'evaluate.py',ROOT/'checks.py',ROOT/'protocol.json',
        PROJECT/'lstm_accuracy_next/accuracy.py',PROJECT/'lstm_pure_next/pure_lstm.py',PROJECT/'lstm_scratch/lstm_lab/core.py']
    return {str(p.relative_to(PROJECT)).replace('\\','/'):a.sha(p) for p in files}


def validate():
    p=a.read_json(ROOT/'protocol.json');assert a.read_json(ROOT/'runs/registration.json')['sources']==stamp()
    assert p['data_fingerprint']==a.Data().fingerprint
    return p


def rng_seed(seed,origin,step):return seed*10000000+origin*1000+step


def seed_forward(value,device):
    torch.manual_seed(value)
    if device=='cuda':torch.cuda.manual_seed_all(value)


def gradient_norm(parameters):
    parts=[p.grad.detach().square().sum() for p in parameters if p.grad is not None]
    assert parts
    return torch.stack(parts).sum().sqrt()


def optimize(model,optimizer,closure,random_seed,device,rho=None):
    """rho=None ordinary AdamW; rho>=0 explicit two-pass SAM including zero test."""
    model.train();seed_forward(random_seed,device);optimizer.zero_grad(set_to_none=True)
    first=closure();assert torch.isfinite(first);first.backward()
    parameters=list(model.parameters());first_norm=gradient_norm(parameters)
    assert torch.isfinite(first_norm)
    second=first;perturb_norm=0.;restored=True
    if rho is not None:
        original=[p.detach().clone() for p in parameters]
        perturbations=[]
        try:
            with torch.no_grad():
                for p in parameters:
                    perturbation=torch.zeros_like(p) if p.grad is None else p.grad*(rho/(first_norm+1e-12))
                    p.add_(perturbation);perturbations.append(perturbation)
                perturb_norm=float(torch.stack([v.square().sum() for v in perturbations]).sum().sqrt())
            seed_forward(random_seed,device);optimizer.zero_grad(set_to_none=True)
            second=closure();assert torch.isfinite(second);second.backward()
        finally:
            # Copy the saved values, rather than add/subtract perturbations:
            # float32 cancellation must not modify the unperturbed parameters.
            with torch.no_grad():
                for p,old in zip(parameters,original):p.copy_(old)
            restored=all(torch.equal(p,old) for p,old in zip(parameters,original))
            assert restored
    final_norm=nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
    optimizer.step()
    return {'first_loss':float(first.detach()),'update_loss':float(second.detach()),
        'unclipped_first_gradient_norm':float(first_norm),'second_gradient_norm_before_clip':float(final_norm),
        'perturbation_norm':perturb_norm,'unperturbed_parameters_restored_exactly':restored}


class Averages:
    """FP32 EMA from step50; equal average at50,60,...; latest integer buffers."""
    def __init__(self):self.ema=None;self.swa=None;self.ema_count=0;self.swa_count=0
    @torch.no_grad()
    def update(self,model,step):
        if step<50:return
        state=model.state_dict()
        if self.ema is None:
            assert step==50;self.ema={k:v.detach().clone() for k,v in state.items()};self.ema_count=1
        else:
            for name,value in state.items():
                if value.is_floating_point():self.ema[name].mul_(.98).add_(value,alpha=.02)
                else:self.ema[name].copy_(value)
            self.ema_count+=1
        if step%10==0:
            if self.swa is None:self.swa={k:v.detach().clone() for k,v in state.items()}
            else:
                for name,value in state.items():
                    if value.is_floating_point():self.swa[name].add_((value-self.swa[name])/(self.swa_count+1))
                    else:self.swa[name].copy_(value)
            self.swa_count+=1
    def states(self,model):
        return {'raw':model.state_dict(),'ema98':self.ema,'swa50':self.swa}


def folder(cfg,origin):return ROOT/f'runs/models/{cfg.name}/{cfg.seed}/{origin}'


def sampler(seed,origin,count,windows):
    g=torch.Generator().manual_seed(seed*100000+origin)
    return torch.randint(count,(max(STEPS),windows),generator=g)


class Ledger:
    def __enter__(self):
        self.path=ROOT/'runs/budget.json';self.state=a.read_json(self.path) if self.path.exists() else {'cap_seconds':3600,'charged_seconds':0.,'events':[]}
        assert 'active' not in self.state
        self.begin=time.perf_counter();self.state['active']={'epoch':time.time(),'pid':os.getpid()};a.write_json(self.path,self.state);return self
    def check(self):
        if self.state['charged_seconds']+time.perf_counter()-self.begin>self.state['cap_seconds']:raise RuntimeError('Registered GPU stage cap reached')
    def __exit__(self,typ,value,tb):
        sec=time.perf_counter()-self.begin;self.state['charged_seconds']+=sec;self.state.pop('active')
        self.state['events'].append({'seconds':sec,'complete':typ is None,'epoch':time.time()});a.write_json(self.path,self.state)


def train(cfg,origin,device='cuda'):
    validate();assert device=='cuda','CPU is for checks, not candidate fitting'
    token=a.read_json(ROOT/'runs/gpu_authorization.json')
    assert token['protocol_sha256']==a.sha(ROOT/'protocol.json') and token['parent_authorized']
    if cfg.seed!=42 or origin not in DEV:
        frozen=a.read_json(ROOT/'runs/frozen.json');assert frozen['sources']==stamp() and frozen['candidates']
        assert any(c['config']['head']==cfg.head and (c['config']['optimizer_kind']==cfg.optimizer_kind or cfg.optimizer_kind in ['adamw','adamw2x']) for c in frozen['candidates'])
    a.runtime(cfg.seed);data=a.Data();bank=a.Bank(data,origin,cfg,device)
    a.runtime(cfg.seed);model=a.Model(cfg).to(device)
    assert not any(isinstance(module,nn.modules.batchnorm._BatchNorm) for module in model.modules())
    initial_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    indices=sampler(cfg.seed,origin,len(bank.origins)-1,cfg.windows)
    identity={'sources':stamp(),'config':dataclasses.asdict(cfg),'origin':origin,'data':data.fingerprint,'steps':STEPS,
        'initial_state_sha256':initial_hash,'sampler_sha256':hashlib.sha256(indices.numpy().tobytes()).hexdigest()}
    out=folder(cfg,origin)
    if (out/'complete.json').exists():assert a.read_json(out/'complete.json')['identity']==identity;return
    assert not any(out.glob('*.pt')),'Interrupted checkpoints require recorded recovery, never overwrite'
    out.mkdir(parents=True,exist_ok=True);opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
    averaged=Averages();history=[];losses=[];passes=0;updates=0
    with Ledger() as ledger:
        torch.cuda.reset_peak_memory_stats()
        for step in range(1,max(STEPS)+1):
            ledger.check();b=bank.batch(indices[step-1].to(device))
            closure=lambda:a.loss(model(b),b,cfg,bank.scales)
            for _ in range(2 if cfg.optimizer_kind=='adamw2x' else 1):
                info=optimize(model,opt,closure,rng_seed(cfg.seed,origin,step),device,cfg.rho if cfg.optimizer_kind.startswith('sam') else None)
                updates+=1;passes+=2 if cfg.optimizer_kind.startswith('sam') else 1
            losses.append(info['first_loss'])
            if not cfg.diagnostic_only:averaged.update(model,step)
            if step in STEPS:
                states={'raw':model.state_dict()} if cfg.diagnostic_only else averaged.states(model)
                assert cfg.diagnostic_only or (averaged.ema_count==step-49 and averaged.swa_count==(step-50)//10+1)
                for name,state in states.items():
                    restored=a.Model(cfg).to(device);restored.load_state_dict(state)
                    pred=a.infer(restored,bank);assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
                    path=out/f'{name}_{step:04}';np.save(str(path)+'.npy',pred)
                    torch.save({'config':dataclasses.asdict(cfg),'state_dict':state,'identity':identity,'macro_step':step,
                        'optimizer_updates':updates,'forward_backward_passes':passes,'readout':name,
                        'ema_count':averaged.ema_count,'swa_count':averaged.swa_count},str(path)+'.pt')
                    del restored
                row={'macro_step':step,'optimizer_updates':updates,'forward_backward_passes':passes,'loss_last100':float(np.mean(losses[-100:])),
                    'seconds':time.perf_counter()-ledger.begin,**info};history.append(row)
                print(__import__('json').dumps({'config':cfg.name,'origin':origin,**row}),flush=True)
        a.write_json(out/'complete.json',{'identity':identity,'history':history,'parameters':sum(p.numel() for p in model.parameters()),
            'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'environment':{'torch':str(torch.__version__),'numpy':np.__version__,'cuda':torch.version.cuda,
            'strict_deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'cudnn_benchmark':torch.backends.cudnn.benchmark,'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32}})
    del model,bank,averaged;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['screen','train']);p.add_argument('--config',type=int,default=0)
    p.add_argument('--origin',type=int,default=720);p.add_argument('--seed',type=int,default=42);args=p.parse_args()
    if args.mode=='screen':
        for cfg in configurations():
            for origin in DEV:train(cfg,origin)
    else:
        cfg=configurations()[args.config];cfg.seed=args.seed;train(cfg,args.origin)
