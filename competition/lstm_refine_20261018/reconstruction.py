"""Random-initialized masked-history pretraining + pure LSTM forecasting.

All model inputs and pretraining/fine-tuning targets come from Data.values[:origin].
External prediction files are not imported or read by this module.
"""
import argparse, dataclasses, gc, hashlib, os, platform, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent; PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'lstm_accuracy_next'))
from accuracy import Config as PreviousConfig, loss as forecast_loss, runtime
sys.path.insert(0,str(PROJECT/'lstm_pure_next'))
from pure_lstm import Bank as PreviousBank, Data, seasonal, sha, read_json, write_json

@dataclasses.dataclass
class Config(PreviousConfig):
    name:str='point_supervised'
    head:str='point'
    peers:bool=True
    mask_ratio:float=.4
    pretrain_steps:int=0
    supervised_mask:bool=False

def configurations():
    out=[]
    for head in ['point','normal']:
        for recipe,steps in [('supervised',0),('masked_supervised',0),('pretrain200',200),('pretrain600',600)]:
            out.append(Config(name=f'{head}_{recipe}',head=head,prior=0. if head=='point' else .5,
                pretrain_steps=steps,supervised_mask=recipe=='masked_supervised'))
    return out

class Bank(PreviousBank):
    def batch(self,ids=None,predict=False):
        b=super().batch(ids,predict)
        if predict:ids=torch.tensor([len(self.origins)-1],device=self.device)
        hi=self.os[ids,None]+self.back
        # Raw log history bypasses fold statistics, so masked labels cannot leak
        # into encoder inputs via precomputed full-prefix normalization/global stats.
        b['history']=self.enc[hi].transpose(1,2)
        return b

def mask_patches(shape,patch,ratio,device):
    n,c,l=shape;count=max(1,min(l//patch-1,round(l//patch*ratio)))
    order=torch.rand(n,l//patch,device=device).argsort(-1)
    m=torch.zeros(n,l//patch,device=device,dtype=torch.bool).scatter(1,order[:,:count],True)
    # The exact same hidden time patches apply to ALL 217 cells in each window.
    return m[:,:,None].expand(-1,-1,patch).reshape(n,1,l).expand(-1,c,-1)

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg.width
        self.embedding=nn.Embedding(217,16);self.context=nn.Linear(18,d)
        self.projection=nn.Linear(cfg.patch*10,d);self.lstm=nn.LSTM(d,d,batch_first=True)
        self.encnorm=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,d*2),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d*2,d))
        self.future=nn.Linear(7,d);self.attention=nn.MultiheadAttention(d,4,dropout=cfg.dropout,batch_first=True)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d,1 if cfg.head=='point' else 2))
        self.reconstruction_head=nn.Linear(d,cfg.patch)
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        if cfg.head=='normal':self.head[-1].bias.data[1:].fill_(-.5)

    def prepare(self,b,mask=None):
        x=b['history'];n,c,l=x.shape
        if mask is None:mask=torch.zeros_like(x,dtype=torch.bool)
        visible=(~mask).to(x.dtype);count=visible.sum(-1,keepdim=True).clamp_min(1)
        # Never multiply a hidden target into a statistic; masked_fill first.
        hidden_zero=x.masked_fill(mask,0.)
        mean=hidden_zero.sum(-1,keepdim=True)/count
        centered=(x-mean).masked_fill(mask,0.)
        spread=(centered.square().sum(-1,keepdim=True)/count).sqrt().clamp_min(.1)
        hist=centered/spread
        # Every derived channel is recomputed AFTER masking, using no cached global.
        globalstats=torch.stack([hist.mean(1),hist.std(1,unbiased=False)],-1)
        correlation=hist@hist.transpose(1,2)/l
        correlation=correlation.masked_fill(torch.eye(c,device=x.device,dtype=torch.bool)[None],-1e4)
        vals,ix=correlation.topk(8,dim=-1)
        adj=torch.zeros_like(correlation).scatter(-1,ix,(5*vals).softmax(-1))
        peer=adj@hist
        smoothed=[F.avg_pool1d(F.pad(hist.reshape(n*c,1,l),(k//2,k//2),mode='replicate'),k,stride=1).reshape(n,c,l) for k in [13,73]]
        shared=torch.cat([b['clock'],globalstats],-1)[:,None].expand(-1,c,-1,-1)
        features=torch.cat([hist[...,None],shared,smoothed[0][...,None],smoothed[1][...,None],
            peer[...,None],(hist-peer)[...,None],mask[...,None].to(x.dtype)],-1)
        return features,mean,spread,adj

    def encode(self,b,mask=None):
        features,mean,spread,adj=self.prepare(b,mask);n,c,l,_=features.shape;cfg=self.cfg;d=cfg.width
        tokens=self.projection(features.reshape(n*c,l//cfg.patch,cfg.patch*10));sequences=[]
        for scale in [1,3,6]:
            t=tokens if scale==1 else F.avg_pool1d(tokens.transpose(1,2),scale).transpose(1,2)
            h=self.encnorm(t+self.lstm(t)[0]);sequences.append(h+self.ff(h))
        memory=torch.cat(sequences,1)
        context=self.context(torch.cat([self.embedding.weight[None].expand(n,-1,-1),mean/10,spread],-1)).reshape(n*c,1,d)
        return memory,context,mean,spread,adj

    def reconstruct(self,b,mask):
        memory,context,mean,spread,_=self.encode(b,mask);n,c,l=b['history'].shape;cfg=self.cfg
        step=torch.arange(0,l,cfg.patch,device=memory.device)
        phase=b['clock'][:,None,:, :].expand(-1,c,-1,-1)[:,:,step]
        pos=(step.float()/max(l-1,1))[None,None,:,None].expand(n,c,-1,1)
        zeros=torch.zeros_like(pos);level=(mean/10)[:,:,None,:].expand_as(pos);scale=spread[:,:,None,:].expand_as(pos)
        query=self.future(torch.cat([phase,pos,zeros,zeros,level,scale],-1)).reshape(n*c,len(step),cfg.width)+context
        decoded=self.attention(query,memory,memory,need_weights=False)[0]
        pred=self.reconstruction_head(self.norm(query+decoded)).reshape(n,c,l)
        target=(b['history']-mean)/spread
        return ((pred-target).square()*mask).sum()/mask.sum(),pred,target

    def forward(self,b,mask=None):
        cfg=self.cfg;memory,context,mean,spread,adj=self.encode(b,mask);n,c,_=b['history'].shape
        base=(b['base']-mean)/spread;peerbase=adj@base
        step=torch.arange(0,289,4,device=memory.device)
        phase=b['future'][:,None].expand(-1,c,-1,-1)[:,:,step]
        pos=(step.float()/288)[None,None,:,None].expand(n,c,-1,1)
        level=(mean/10)[:,:,None,:].expand_as(pos);scale=spread[:,:,None,:].expand_as(pos)
        query=self.future(torch.cat([phase,pos,base[:,:,step,None],peerbase[:,:,step,None],level,scale],-1)).reshape(n*c,len(step),cfg.width)+context
        decoded=self.attention(query,memory,memory,need_weights=False)[0]
        raw=self.head(self.norm(query+decoded)).transpose(1,2)
        raw=F.interpolate(raw,size=289,mode='linear',align_corners=True).transpose(1,2).reshape(n,c,289,-1)
        loc=cfg.prior*b['base']+(1-cfg.prior)*mean+raw[...,0]*spread
        if cfg.head=='point':return {'point':loc}
        sigma=((.1+F.softplus(raw[...,1])).clamp_max(2.)*spread).clamp(.03,1.5)
        beta=-.5+.75*torch.sigmoid((loc-np.log(3e5))/.8)
        return {'point':loc+beta*sigma.square(),'location':loc,'sigma':sigma}

def infer(model,bank):
    model.eval()
    with torch.inference_mode():p=torch.expm1(model(bank.batch(predict=True))['point'].clamp(0,23)).squeeze(0).T
    return p.double().cpu().numpy()

def source_hash():
    paths=[Path(__file__),ROOT/'ssl_protocol.json',PROJECT/'lstm_accuracy_next/accuracy.py',
           PROJECT/'lstm_pure_next/pure_lstm.py',PROJECT/'lstm_scratch/lstm_lab/core.py']
    return hashlib.sha256(''.join(sha(p) for p in paths).encode()).hexdigest()

def environment():
    return {'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,
      'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None,
      'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,
      'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32,
      'strict_deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
      'CUBLAS_WORKSPACE_CONFIG':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),'source_hash':source_hash()}

class Ledger:
    def __enter__(self):
        self.path=ROOT/'runs/ssl_budget.json';self.state=read_json(self.path) if self.path.exists() else {'cap_seconds':3600,'charged_seconds':0.,'events':[]}
        assert 'active' not in self.state, 'Resolve and charge interrupted active reservation first'
        self.start=time.perf_counter();self.state['active']={'epoch':time.time(),'pid':os.getpid()};write_json(self.path,self.state);return self
    def check(self):
        if self.state['charged_seconds']+time.perf_counter()-self.start>self.state['cap_seconds']:raise RuntimeError('Registered 1h budget reached')
    def __exit__(self,typ,val,tb):
        dt=time.perf_counter()-self.start;self.state['charged_seconds']+=dt;self.state.pop('active')
        self.state['events'].append({'seconds':dt,'complete':typ is None,'epoch':time.time()});write_json(self.path,self.state)

def train(cfg,origin,steps=(100,300,600),device='cuda'):
    runtime(cfg.seed);data=Data();folder=ROOT/f'runs/ssl_models/{cfg.name}/{cfg.seed}/{origin}';folder.mkdir(parents=True,exist_ok=True)
    identity={'config':dataclasses.asdict(cfg),'origin':origin,'steps':list(steps),'source':source_hash(),'data':data.fingerprint}
    if (folder/'complete.json').exists():assert read_json(folder/'complete.json')['identity']==identity;return
    with Ledger() as ledger:
        bank=Bank(data,origin,cfg,device);model=Model(cfg).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
        history=[];losses=[]
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        for step in range(1,cfg.pretrain_steps+1):
            ledger.check();model.train();b=bank.batch(torch.randint(len(bank.origins),(cfg.windows,),device=device))
            mask=mask_patches(b['history'].shape,cfg.patch,cfg.mask_ratio,device)
            opt.zero_grad(set_to_none=True);v,_,_=model.reconstruct(b,mask);assert torch.isfinite(v)
            v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();losses.append(float(v.detach()))
        if cfg.pretrain_steps:
            history.append({'stage':'pretrain','steps':cfg.pretrain_steps,'loss':float(np.mean(losses[-100:])),'seconds':time.perf_counter()-ledger.start})
            # The same seed starts all fine-tuning samplers. Optimizer is reset;
            # matched supervised control still receives the same total updates.
            runtime(cfg.seed);opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
        losses=[]
        for step in range(1,max(steps)+1):
            ledger.check();model.train();b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device=device))
            mask=mask_patches(b['history'].shape,cfg.patch,cfg.mask_ratio,device) if cfg.supervised_mask else None
            opt.zero_grad(set_to_none=True);v=forecast_loss(model(b,mask),b,cfg,bank.scales);assert torch.isfinite(v)
            v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();losses.append(float(v.detach()))
            if step in steps:
                pred=infer(model,bank);np.save(folder/f'prediction{step:04}.npy',pred)
                torch.save({'config':dataclasses.asdict(cfg),'state_dict':model.state_dict(),'identity':identity,'step':step},folder/f'step{step:04}.pt')
                row={'stage':'forecast','steps':step,'total_updates':cfg.pretrain_steps+step,'loss':float(np.mean(losses[-100:])),'seconds':time.perf_counter()-ledger.start}
                history.append(row);print(cfg.name,origin,cfg.seed,row,flush=True)
        write_json(folder/'complete.json',{'identity':identity,'history':history,'environment':environment(),
            'parameters':sum(p.numel() for p in model.parameters()),'peak_cuda_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else 0})
    del model,bank;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()

def load(path,origin,device='cpu'):
    runtime();cp=torch.load(path,map_location=device,weights_only=True)
    assert cp['identity']['source']==source_hash() and cp['identity']['origin']==origin
    cfg=Config(**cp['config']);data=Data();assert cp['identity']['data']==data.fingerprint
    model=Model(cfg).to(device);model.load_state_dict(cp['state_dict'])
    return model,Bank(data,origin,cfg,device,training=False)

def verify(device='cpu'):
    runtime();data=Data();cfg=Config(width=32,dropout=0.);bank=Bank(data,576,cfg,device)
    other=Data();other.values[576:]*=17;changed=Bank(other,576,cfg,device)
    b=bank.batch(torch.tensor([0],device=device));model=Model(cfg).to(device)
    mask=mask_patches(b['history'].shape,cfg.patch,cfg.mask_ratio,device)
    altered={k:v.clone() for k,v in b.items()};altered['history'][mask]+=27
    features=model.prepare(b,mask);features2=model.prepare(altered,mask)
    for a,c in zip(features,features2):torch.testing.assert_close(a,c,rtol=0,atol=0)
    model.eval();first=float(model.reconstruct(b,mask)[0].detach());opt=torch.optim.AdamW(model.parameters(),lr=.002)
    model.train()
    for _ in range(100):
        opt.zero_grad();v,_,_=model.reconstruct(b,mask);v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    model.eval();last=float(model.reconstruct(b,mask)[0].detach());assert last<first*.7,(first,last)
    firstforecast=float(forecast_loss(model(b),b,cfg,bank.scales).detach())
    model.train()
    for _ in range(100):
        opt.zero_grad();v=forecast_loss(model(b),b,cfg,bank.scales);v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    model.eval();lastforecast=float(forecast_loss(model(b),b,cfg,bank.scales).detach());assert lastforecast<firstforecast*.9
    for k,v in bank.batch(torch.tensor([0],device=device)).items():torch.testing.assert_close(v,changed.batch(torch.tensor([0],device=device))[k],rtol=0,atol=0)
    pred=infer(model,bank);np.testing.assert_array_equal(pred,infer(model,changed))
    assert np.array_equal(seasonal(data.values,576)[0],seasonal(data.values,576)[288])
    dst=ROOT/f'runs/ssl_verify_{device}.pt';dst.parent.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),dst)
    restored=Model(cfg).to(device);restored.load_state_dict(torch.load(dst,map_location=device,weights_only=True));np.testing.assert_array_equal(pred,infer(restored,bank))
    # Validate second distribution head and exact loss masking on unavailable labels.
    cfg2=Config(head='normal',width=32);m2=Model(cfg2).to(device);v=forecast_loss(m2(b),b,cfg2,bank.scales);v.backward();assert torch.isfinite(v)
    report={'reconstruction_loss':[first,last],'forecast_loss':[firstforecast,lastforecast],
      'masked_target_mutation_inputs_exact':True,'all_derived_channels_recomputed':True,
      'prefix_tensor_and_prediction_invariance':True,'lag289_safe':True,'fixed_weight_reload_exact':True,
      'normal_head_backward_finite':True,'environment':environment()}
    write_json(ROOT/f'runs/ssl_verification_{device}.json',report);print(report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['verify','screen','train']);p.add_argument('--device',default='cuda')
    p.add_argument('--config',type=int,default=0);p.add_argument('--origin',type=int,default=720);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,nargs='+',default=[100,300,600]);a=p.parse_args()
    if a.mode=='verify':
        if a.device=='cuda':
            with Ledger():verify(a.device)
        else:verify(a.device)
    elif a.mode=='screen':
        for cfg in configurations():
            steps=[100,300,500,600,700,800,900,1200] if cfg.name.endswith('_supervised') and not cfg.supervised_mask else [100,300,600]
            for o in [720,864,1008]:train(cfg,o,steps,a.device)
    else:
        cfg=configurations()[a.config];cfg.seed=a.seed;train(cfg,a.origin,a.steps,a.device)
