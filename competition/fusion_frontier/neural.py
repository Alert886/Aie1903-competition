"""Scratch N-HiTS-inspired interpolation and TSMixer-inspired patch mixing.

These are independent mechanism adaptations, not claims of exact paper replication.
No foundation predictions or pretrained weights enter either training loss.
"""
import argparse,time,gc
from dataclasses import replace
from common import *
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(ROBUST))
from research.model import Config,loss_fn,decode
from research.data import Bank
from research.train import infer
from lstm_lab.engine import seed_all

class Interpolation(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;self.pools=[24,12,3];self.knots=[12,24,97]
        self.embedding=nn.Embedding(217,16)
        self.blocks=nn.ModuleList()
        for pool,knots in zip(self.pools,self.knots):
            self.blocks.append(nn.Sequential(nn.Linear(288//pool+16+4,256),nn.ReLU(),nn.Dropout(.1),
                nn.Linear(256,256),nn.ReLU(),nn.Linear(256,288+knots)))
    def forward(self,b):
        x=b['x'];mu=x.mean(1,keepdim=True);sd=x.std(1,keepdim=True,unbiased=False).clamp_min(.1)
        residual=(x-mu)/sd;pred=torch.zeros((len(x),289),device=x.device)
        context=torch.cat([self.embedding(b['cell']),b['clock'][:,-1],mu,sd],-1)
        for pool,knots,block in zip(self.pools,self.knots,self.blocks):
            pooled=F.avg_pool1d(residual[:,None],pool).squeeze(1)
            theta=block(torch.cat([pooled,context],-1))
            residual=residual-theta[:,:288]
            pred=pred+F.interpolate(theta[:,None,288:],size=289,mode='linear',align_corners=False).squeeze(1)
        center=b['base'] if self.cfg.seasonal else b['mean'][:,None]+mu*b['std'][:,None]
        return center+.25*pred*sd*b['std'][:,None]

class MixerBlock(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(128);self.temporal=nn.Sequential(nn.Linear(24,48),nn.GELU(),nn.Linear(48,24))
        self.feature=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,128))
    def forward(self,x):
        x=x+self.temporal(self.norm(x).transpose(1,2)).transpose(1,2)
        return x+self.feature(x)

class TemporalMixer(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        self.embedding=nn.Embedding(217,128);self.project=nn.Linear(12*5,128)
        self.blocks=nn.Sequential(MixerBlock(),MixerBlock(),MixerBlock())
        self.temporal=nn.Linear(24,25);self.out=nn.Linear(128,12)
    def forward(self,b):
        x=b['x'];mu=x.mean(1,keepdim=True);sd=x.std(1,keepdim=True,unbiased=False).clamp_min(.1)
        features=torch.cat([((x-mu)/sd)[:,:,None],b['clock'],b['global']],-1)
        z=self.project(features.reshape(len(x),24,60))+self.embedding(b['cell'])[:,None]
        z=self.blocks(z);z=self.temporal(z.transpose(1,2)).transpose(1,2)
        pred=self.out(z).flatten(1)[:,:289]
        center=b['base'] if self.cfg.seasonal else b['mean'][:,None]+mu*b['std'][:,None]
        return center+.25*pred*sd*b['std'][:,None]

def config(name,seed=42):
    family,season,lr=name.split('_')
    return Config(name=name,seed=seed,seasonal=season=='season',partial_targets=True,stride=3,
        lr=float(lr),loss='pinball',quantile=.4,metric_weight=.25,spatial=False,multiscale=False,batch_size=256)

def make(cfg):return (Interpolation if cfg.name.startswith('nhits') else TemporalMixer)(cfg)

def identity(cfg,origin,steps):
    return {'config':cfg.to_dict(),'origin':origin,'steps':steps,'data':Data().fingerprint,
        'source':source_hash(['neural.py','common.py','protocol.json']),
        'reused_source':{str(p.relative_to(ROBUST)):sha(p) for p in (ROBUST/'research').glob('*.py')}}

def train(cfg,origin,steps,budget):
    dest=ROOT/f'runs/neural/{cfg.name}/seed{cfg.seed}/{origin}';dest.mkdir(parents=True,exist_ok=True)
    ident=identity(cfg,origin,steps)
    if (dest/'complete.json').exists():assert read_json(dest/'complete.json')['identity']==ident;return
    seed_all(cfg.seed);torch.set_num_threads(4);bank=Bank(Data(),origin,cfg,'cuda');model=make(cfg).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=1e-3);start=time.perf_counter();rows=[]
    torch.cuda.reset_peak_memory_stats();step=0;epoch=0;losses=[]
    while step<max(steps):
        epoch+=1;gen=torch.Generator(device='cuda').manual_seed(cfg.seed+epoch)
        indexes=torch.randperm(bank.size,device='cuda',generator=gen)
        for start_index in range(0,bank.size,cfg.batch_size):
            budget.check();model.train();b=bank.batch(indexes[start_index:start_index+cfg.batch_size]);opt.zero_grad(set_to_none=True)
            pred=model(b);loss=loss_fn(pred,b,cfg,bank.scales)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();step+=1
            losses.append(float(loss.detach()))
            if step in steps:
                p=infer(model,bank);np.save(dest/f'prediction{step}.npy',p)
                torch.save({'identity':ident,'step':step,'scaler':bank.scaler,
                    'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()}},dest/f'step{step}.pt')
                rows.append({'step':step,'mean_train_loss':float(np.mean(losses)),'seconds':time.perf_counter()-start,
                    'parameters':sum(v.numel() for v in model.parameters()),'peak_bytes':torch.cuda.max_memory_allocated()})
                losses=[];print(cfg.name,cfg.seed,origin,step,round(rows[-1]['seconds'],1),flush=True)
            if step==max(steps):break
    write_json(dest/'complete.json',{'identity':ident,'rows':rows,'versions':{'torch':torch.__version__,'cuda':torch.version.cuda}})
    del bank,model,opt;gc.collect();torch.cuda.empty_cache()

def verify():
    data=Data();results=[]
    for name in ['nhits_direct_0.0005','mixer_direct_0.0005']:
        seed_all(42);torch.set_num_threads(4);cfg=config(name);bank=Bank(data,864,cfg,'cuda');model=make(cfg).cuda()
        b=bank.batch(torch.arange(16,device='cuda'));opt=torch.optim.AdamW(model.parameters(),lr=.001)
        model.eval();before=float(loss_fn(model(b),b,cfg,bank.scales).detach())
        for i in range(400):
            opt.zero_grad(set_to_none=True);loss=loss_fn(model(b),b,cfg,bank.scales);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        after=float(loss_fn(model(b),b,cfg,bank.scales).detach());assert after<before*.5,(before,after)
        original=infer(model,bank);data2=Data();data2.values[864:]*=17;bank2=Bank(data2,864,cfg,'cuda')
        np.testing.assert_array_equal(original,infer(model,bank2))
        restored=make(cfg).cuda();restored.load_state_dict(model.state_dict());np.testing.assert_array_equal(original,infer(restored,bank))
        results.append({'name':name,'small_batch_loss_before':before,'after':after,'future_mutation_unchanged':True,'reload_exact':True})
    write_json(ROOT/'runs/neural_verification.json',results);print('NEURAL_VERIFIED',results,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['verify','screen','train']);p.add_argument('--name');p.add_argument('--seed',type=int,default=42);p.add_argument('--origins',nargs='+',type=int,default=DEV);p.add_argument('--steps',nargs='+',type=int,default=[200,600,1200]);a=p.parse_args()
    with Budget(BASE/'runs/main/budget.json','verify' if a.mode=='verify' else 'search') as budget:
        if a.mode=='verify':verify()
        else:
            names=[a.name] if a.mode=='train' else [f'{f}_{s}_{lr}' for f in ['nhits','mixer'] for s in ['direct','season'] for lr in ['0.0001','0.0005']]
            for name in names:
                for origin in a.origins:train(config(name,a.seed),origin,a.steps,budget)
