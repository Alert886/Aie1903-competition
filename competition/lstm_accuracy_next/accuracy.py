"""Independent multiscale LSTM with distribution heads; raw competition data only."""
import argparse,dataclasses,gc,hashlib,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'lstm_pure_next'
sys.path.insert(0,str(PREVIOUS))
from pure_lstm import Bank,Data,seasonal,sha,read_json,write_json,metrics

@dataclasses.dataclass
class Config:
    name:str='point_none_direct'
    lookback:int=288
    width:int=128
    patch:int=12
    transform:str='log'
    seasonal:str='smooth'
    quantile:float=.45
    head:str='point'
    peers:bool=False
    prior:float=0.
    augment:float=0.
    multiscale:bool=True
    short_anchor:float=0.
    metric_weight:float=3.
    lr:float=1e-4
    windows:int=4
    seed:int=42
    dropout:float=.1

def configurations():
    out=[]
    for head in ['point','mq','normal']:
        for peer in [False,True]:
            for variant in ['direct','season','augment','short_anchor']:
                out.append(Config(name=f'{head}_{"peer" if peer else "none"}_{variant}',head=head,peers=peer,
                  prior=.5 if variant=='season' else 0.,augment=.1 if variant=='augment' else 0.,short_anchor=1. if variant=='short_anchor' else 0.))
    return out

def runtime(seed=42):
    torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg.width
        self.embedding=nn.Embedding(217,16);self.context=nn.Linear(18,d)
        self.projection=nn.Linear(cfg.patch*9,d);self.lstm=nn.LSTM(d,d,batch_first=True)
        self.encnorm=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,d*2),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d*2,d))
        self.future=nn.Linear(7,d);self.attention=nn.MultiheadAttention(d,4,dropout=cfg.dropout,batch_first=True)
        self.norm=nn.LayerNorm(d);outputs={'point':1,'mq':5,'normal':2}[cfg.head]
        self.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d,outputs))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        if cfg.head=='mq':self.head[-1].bias.data[1:].fill_(-2.)
        if cfg.head=='normal':self.head[-1].bias.data[1:].fill_(-.5)

    def forward(self,b):
        cfg=self.cfg;x=b['x'];n,c,l=x.shape;d=cfg.width
        wm=x.mean(-1,keepdim=True);ws=x.std(-1,keepdim=True,unbiased=False).clamp_min(.1);z=(x-wm)/ws
        basez=(b['base']-b['mu'][None,:,None])/b['sd'][None,:,None]
        if cfg.peers:
            # Correlations use this input window only; no future other-cell values.
            correlation=z @ z.transpose(1,2)/l
            correlation=correlation.masked_fill(torch.eye(c,device=x.device,dtype=torch.bool)[None],-1e4)
            vals,ix=correlation.topk(8,dim=-1);adj=torch.zeros_like(correlation).scatter(-1,ix,(5*vals).softmax(-1))
            peer=adj @ z;peerbase=adj @ basez
        else:peer=torch.zeros_like(z);peerbase=torch.zeros_like(basez)
        hist=z
        if self.training and cfg.augment:
            mask=(torch.rand(n,c,l//cfg.patch,1,device=x.device)<cfg.augment).expand(-1,-1,-1,cfg.patch).reshape(n,c,l)
            hist=hist.masked_fill(mask,0.)+.03*torch.randn_like(hist)
        pooled=[]
        for k in [13,73]:pooled.append(F.avg_pool1d(F.pad(hist.reshape(n*c,1,l),(k//2,k//2),mode='replicate'),k,stride=1).reshape(n,c,l))
        shared=torch.cat([b['clock'],b['global']],-1)[:,None].expand(-1,c,-1,-1)
        features=torch.cat([hist[...,None],shared,pooled[0][...,None],pooled[1][...,None],peer[...,None],(hist-peer)[...,None]],-1)
        tokens=self.projection(features.reshape(n*c,l//cfg.patch,cfg.patch*9));sequences=[]
        for scale in [1,3,6] if cfg.multiscale else [1]:
            t=tokens if scale==1 else F.avg_pool1d(tokens.transpose(1,2),scale).transpose(1,2)
            h=self.encnorm(t+self.lstm(t)[0]);sequences.append(h+self.ff(h))
        memory=torch.cat(sequences,1)
        context=self.context(torch.cat([self.embedding.weight[None].expand(n,-1,-1),wm,ws],-1)).reshape(n*c,1,d)
        step=torch.arange(0,289,4,device=x.device)
        phase=b['future'][:,None].expand(-1,c,-1,-1)[:,:,step]
        pos=(step.float()/288)[None,None,:,None].expand(n,c,-1,1)
        ownbase=((basez-wm)/ws)[:,:,step,None]
        otherbase=peerbase[:,:,step,None]
        level=wm[:,:,None,:].expand(-1,-1,len(step),-1);spread=ws[:,:,None,:].expand(-1,-1,len(step),-1)
        query=self.future(torch.cat([phase,pos,ownbase,otherbase,level,spread],-1)).reshape(n*c,len(step),d)+context
        decoded=self.attention(query,memory,memory,need_weights=False)[0]
        raw=self.head(self.norm(query+decoded)).transpose(1,2)
        raw=F.interpolate(raw,size=289,mode='linear',align_corners=True).transpose(1,2).reshape(n,c,289,-1)
        factor=ws*b['sd'][None,:,None]
        center=cfg.prior*b['base']+(1-cfg.prior)*(wm*b['sd'][None,:,None]+b['mu'][None,:,None])
        loc=center+raw[...,0]*factor
        if cfg.short_anchor:
            recent=b['mu'][None,:,None]+b['sd'][None,:,None]*x[...,-12:].mean(-1,keepdim=True)
            corresponding=b['base'][...,276:288].mean(-1,keepdim=True)
            adjustment=(recent-corresponding).clamp(-.7,.7)
            loc=loc+cfg.short_anchor*adjustment*torch.exp(-torch.arange(289,device=x.device)/72.)
        if cfg.head=='point':return {'point':loc}
        if cfg.head=='mq':
            intervals=F.softplus(raw[...,1:])*factor[...,None]
            q40=loc-intervals[...,0];q20=q40-intervals[...,1]
            q60=loc+intervals[...,2];q80=q60+intervals[...,3]
            quantiles=torch.stack([q20,q40,loc,q60,q80],-1)
            # Smooth predicted-level rule: lower quantiles at low flow, higher at peaks.
            mix=.25+.5*torch.sigmoid((loc-np.log(3e5))/.8)
            return {'point':(1-mix)*q40+mix*q60,'quantiles':quantiles}
        sigma=(.1+F.softplus(raw[...,1])).clamp_max(2.)*factor
        sigma=sigma.clamp(.03,1.5)
        beta=-.5+.75*torch.sigmoid((loc-np.log(3e5))/.8)
        return {'point':loc+beta*sigma.square(),'location':loc,'sigma':sigma}

def loss(out,b,cfg,scales):
    w=b['weight'];den=w.sum()*217;sd=b['sd'][None,:,None]
    if cfg.head=='mq':
        error=(out['quantiles']-b['target'][...,None])/sd[...,None]
        q=torch.tensor([.2,.4,.5,.6,.8],device=error.device)
        primary=(torch.maximum(-q*error,(1-q)*error)*w[...,None]).sum()/den/5/max(scales['pinball'],1e-6)
    elif cfg.head=='normal':
        z=(b['target']-out['location'])/out['sigma']
        primary=((.5*z.square()+torch.log(out['sigma']/sd))*w).sum()/den
    else:
        error=(out['point']-b['target'])/sd
        primary=(torch.maximum(-cfg.quantile*error,(1-cfg.quantile)*error)*w).sum()/den/max(scales['pinball'],1e-6)
    pred=torch.expm1(out['point'].clamp(0,23));e=pred-b['y'];a=e.abs()
    def avg(v):return (v*w).sum()/den
    terms=[avg(a)/scales['MAE'],torch.sqrt(avg(e.square())+1)/scales['RMSE'],avg(a/b['y'])*100/scales['MAPE']]
    for key,t in [('M3',3e5),('M6',1e6)]:
        sub=w*(b['y']>=t);terms.append((a/b['y']*sub).sum()/sub.sum().clamp_min(1)*100/scales[key])
    return primary+cfg.metric_weight*torch.stack(terms).mean()

def infer(model,bank):
    model.eval()
    with torch.inference_mode():pred=torch.expm1(model(bank.batch(predict=True))['point'].clamp(0,23)).squeeze(0).T
    return pred.double().cpu().numpy()

def source_hash():
    paths=[Path(__file__),ROOT/'protocol.json',PREVIOUS/'pure_lstm.py',ROOT.parent/'lstm_scratch/lstm_lab/core.py']
    return hashlib.sha256(''.join(sha(p) for p in paths).encode()).hexdigest()

class Ledger:
    def __enter__(self):
        self.p=ROOT/'runs/budget.json';self.state=read_json(self.p) if self.p.exists() else {'cap_seconds':7200,'charged_seconds':0.,'events':[]}
        self.start=time.perf_counter();return self
    def check(self):
        if self.state['charged_seconds']+time.perf_counter()-self.start>=7200:raise RuntimeError('Pure accuracy GPU budget reached')
    def __exit__(self,typ,value,tb):
        seconds=time.perf_counter()-self.start;self.state['charged_seconds']+=seconds
        self.state['events'].append({'seconds':seconds,'complete':typ is None,'utc_epoch':time.time()});write_json(self.p,self.state)

def train(cfg,origin,steps=(100,250,500,1000)):
    runtime(cfg.seed);data=Data();folder=ROOT/f'runs/models/{cfg.name}/seed{cfg.seed}/{origin}';folder.mkdir(parents=True,exist_ok=True)
    identity={'config':dataclasses.asdict(cfg),'origin':origin,'steps':list(steps),'source':source_hash(),'data':data.fingerprint}
    if (folder/'complete.json').exists():assert read_json(folder/'complete.json')['identity']==identity;return
    with Ledger() as ledger:
        bank=Bank(data,origin,cfg,'cuda');model=Model(cfg).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
        history=[];values=[];torch.cuda.reset_peak_memory_stats()
        for step in range(1,max(steps)+1):
            ledger.check();model.train();b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
            opt.zero_grad(set_to_none=True);v=loss(model(b),b,cfg,bank.scales);assert torch.isfinite(v)
            v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();values.append(float(v.detach()))
            if step in steps:
                np.save(folder/f'prediction{step:04}.npy',infer(model,bank))
                torch.save({'config':dataclasses.asdict(cfg),'state_dict':model.state_dict(),'identity':identity,'step':step},folder/f'step{step:04}.pt')
                row={'step':step,'loss':float(np.mean(values[-100:])),'seconds':time.perf_counter()-ledger.start};history.append(row);print(cfg.name,origin,cfg.seed,row,flush=True)
        write_json(folder/'complete.json',{'identity':identity,'history':history,'parameters':sum(p.numel() for p in model.parameters()),'peak_cuda_bytes':torch.cuda.max_memory_allocated()})
    del bank,model;gc.collect();torch.cuda.empty_cache()

def load(path,origin,device='cuda'):
    runtime();checkpoint=torch.load(path,map_location=device,weights_only=True);cfg=Config(**checkpoint['config'])
    assert checkpoint['identity']['source']==source_hash() and checkpoint['identity']['origin']==origin
    data=Data();assert data.fingerprint==checkpoint['identity']['data'];model=Model(cfg).to(device);model.load_state_dict(checkpoint['state_dict'])
    return model,Bank(data,origin,cfg,device,training=False)

def verify(device):
    runtime();data=Data();rows=[]
    for head in ['point','mq','normal']:
        cfg=Config(head=head,peers=True,width=64,short_anchor=1.);bank=Bank(data,576,cfg,device);changed=Data();changed.values[576:]*=99;other=Bank(changed,576,cfg,device)
        model=Model(cfg).to(device);b=bank.batch(torch.tensor([0],device=device));opt=torch.optim.AdamW(model.parameters(),lr=.002)
        model.eval();first=float(loss(model(b),b,cfg,bank.scales).detach());model.train()
        for _ in range(120):
            opt.zero_grad();v=loss(model(b),b,cfg,bank.scales);v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        model.eval();last=float(loss(model(b),b,cfg,bank.scales).detach());assert last<first*.9,(head,first,last)
        p=infer(model,bank);np.testing.assert_array_equal(p,infer(model,other))
        assert np.array_equal(seasonal(data.values,576)[0],seasonal(data.values,576)[288])
        if head=='mq':assert (torch.diff(model(b)['quantiles'],dim=-1)>=0).all()
        f=ROOT/f'runs/verify_{head}_{device}.pt';f.parent.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),f)
        restored=Model(cfg).to(device);restored.load_state_dict(torch.load(f,map_location=device,weights_only=True));np.testing.assert_array_equal(p,infer(restored,bank))
        rows.append({'head':head,'first_loss':first,'last_loss':last,'prefix_invariance':True,'reload_exact':True,'lag289_checked':True,'ordered_quantiles':head=='mq'})
    write_json(ROOT/f'runs/verification_{device}.json',rows);print('VERIFIED',device,rows,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['verify','screen','train']);p.add_argument('--device',default='cuda');p.add_argument('--config',type=int,default=0)
    p.add_argument('--origins',type=int,nargs='+',default=[720,864,1008]);p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,nargs='+',default=[100,250,500,1000]);a=p.parse_args()
    if a.mode=='verify':
        if a.device=='cuda':
            with Ledger():verify(a.device)
        else:verify(a.device)
    else:
        for cfg in configurations() if a.mode=='screen' else [configurations()[a.config]]:
            cfg.seed=a.seed
            for origin in a.origins:train(cfg,origin,a.steps)
