"""Independent CycleNet/SOFTS-inspired mechanisms and a compact LSTM, trained from scratch.

No external forecasts, weights, or teacher targets enter training. Mechanism
adaptations are not claimed to reproduce the published architectures exactly.
"""
import argparse, dataclasses, math, time, gc
from support import *
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(ROBUST))
from research.data import available_seasonal
from lstm_lab.engine import seed_all


@dataclasses.dataclass
class Config:
    kind:str='cycle_lstm'
    lookback:int=288
    width:int=128
    quantile:float=.4
    metric_weight:float=.25
    lr:float=3e-4
    knots:int=73
    seed:int=42
    windows:int=8

    @property
    def name(self):return f'{self.kind}_l{self.lookback}_q{self.quantile}_m{self.metric_weight}_k{self.knots}'


class Bank:
    def __init__(self,data,cutoff,cfg,device,train=True):
        raw=data.values[:cutoff].copy();log=np.log1p(raw)
        self.mu=torch.tensor(log.mean(0),device=device,dtype=torch.float32)
        self.sd=torch.tensor(np.maximum(log.std(0),.15),device=device,dtype=torch.float32)
        self.raw=torch.tensor(raw,device=device,dtype=torch.float32)
        self.z=(torch.log1p(self.raw)-self.mu)/self.sd
        self.clock=torch.tensor(data.clock[:cutoff+289],device=device,dtype=torch.float32)
        self.origins=list(range(cfg.lookback,cutoff,6)) if train else []
        self.origins.append(cutoff);self.cutoff=cutoff;self.cfg=cfg;self.device=device
        self.os=torch.tensor(self.origins,device=device)
        self.h=torch.arange(289,device=device);self.back=torch.arange(-cfg.lookback,0,device=device)
        base=np.stack([available_seasonal(raw,o) for o in self.origins])
        self.base=torch.tensor(np.log1p(base),device=device,dtype=torch.float32)
        if train:
            grid=np.array(self.origins[:-1])[:,None]+np.arange(289);mask=grid<cutoff
            y=raw[grid.clip(0,cutoff-1)][mask];p=base[:-1][mask]
            self.scales=metrics(y,p)
            self.hw=torch.tensor(len(mask)/np.maximum(mask.sum(0),1),device=device,dtype=torch.float32)
        else:self.hw=torch.ones(289,device=device)

    def batch(self,ids,predict=False):
        if predict:ids=torch.tensor([len(self.origins)-1],device=self.device)
        o=self.os[ids];hi=o[:,None]+self.back;future=o[:,None]+self.h
        b={'x':self.z[hi].transpose(1,2),'clock':self.clock[hi],
           'past_phase':hi%288,'future_phase':future%288,'mu':self.mu,'sd':self.sd,
           'base':self.base[ids].transpose(1,2)}
        if not predict:
            b['y']=self.raw[future.clamp_max(self.cutoff-1)].transpose(1,2)
            b['mask']=(future<self.cutoff)[:,None,:]
            b['weight']=b['mask']*self.hw
        return b


class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg.width
        self.cycle=nn.Parameter(torch.zeros(217,288)) if cfg.kind.startswith('cycle') else None
        self.embedding=nn.Embedding(217,16)
        self.context=nn.Linear(18,d)
        if 'lstm' in cfg.kind:
            self.input=nn.Linear(12*3,d)
            self.encoder=nn.LSTM(d,d,batch_first=True)
        else:self.encoder=nn.Sequential(nn.Linear(cfg.lookback,d),nn.GELU(),nn.Dropout(.1),nn.Linear(d,d))
        if cfg.kind.startswith('core'):
            self.core=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
            self.score=nn.Linear(d,d)
            self.redistribute=nn.Sequential(nn.Linear(d*2,d),nn.GELU(),nn.Linear(d,d))
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d,d*2),nn.GELU(),nn.Dropout(.1),nn.Linear(d*2,cfg.knots))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,b):
        x=b['x'];batch,cells,length=x.shape
        if self.cycle is not None:
            cycle=self.cycle[None].expand(batch,-1,-1)
            x=x-torch.gather(cycle,2,b['past_phase'][:,None].expand(-1,cells,-1))
        mu=x.mean(-1,keepdim=True);sd=x.std(-1,keepdim=True,unbiased=False).clamp_min(.15)
        norm=(x-mu)/sd
        if 'lstm' in self.cfg.kind:
            clock=b['clock'][:,None].expand(-1,cells,-1,-1)
            token=torch.cat([norm[...,None],clock],-1).reshape(batch*cells,length//12,36)
            encoded=self.encoder(self.input(token))[0][:,-1].reshape(batch,cells,-1)
        else:encoded=self.encoder(norm)
        emb=self.embedding.weight[None].expand(batch,-1,-1)
        encoded=encoded+self.context(torch.cat([emb,mu,sd],-1))
        if self.cfg.kind.startswith('core'):
            core=(self.core(encoded)*self.score(encoded).softmax(1)).sum(1,keepdim=True).expand(-1,cells,-1)
            encoded=encoded+self.redistribute(torch.cat([encoded,core],-1))
        out=self.head(self.norm(encoded))
        if self.cfg.knots!=289:out=F.interpolate(out,size=289,mode='linear',align_corners=False)
        out=out*sd+mu
        if self.cycle is not None:out=out+torch.gather(cycle,2,b['future_phase'][:,None].expand(-1,cells,-1))
        return out*b['sd'][None,:,None]+b['mu'][None,:,None]


def loss(pred,b,cfg,scales):
    weight=b['weight'];den=weight.sum()*217
    err=(pred-torch.log1p(b['y']))/b['sd'][None,:,None]
    pin=torch.maximum(-cfg.quantile*err,(1-cfg.quantile)*err)
    primary=(pin*weight).sum()/den
    if not cfg.metric_weight:return primary
    p=torch.expm1(pred.clamp(0,23));e=p-b['y'];a=e.abs()
    def mean(v,w=weight):return (v*w).sum()/(w.sum()*217)
    items=[mean(a)/scales['MAE'],torch.sqrt(mean(e*e)+1)/scales['RMSE'],mean(a/b['y'])*100/scales['MAPE']]
    for key,t in [('M3',3e5),('M6',1e6)]:
        w=weight*(b['y']>=t);items.append((a/b['y']*w).sum()/w.sum().clamp_min(1)*100/scales[key])
    return primary+cfg.metric_weight*torch.stack(items).mean()


def infer(model,bank):
    model.eval()
    with torch.inference_mode():p=torch.expm1(model(bank.batch(None,True)).clamp(0,23)).squeeze(0).T
    return p.double().cpu().numpy()


def code_hash():
    return hashlib.sha256((sha(__file__)+sha(ROOT/'support.py')+sha(ROOT/'protocol.json')).encode()).hexdigest()


def train(cfg,origin,steps=(100,300,600)):
    torch.set_num_threads(4);seed_all(cfg.seed)
    out=ROOT/f'runs/neural/{cfg.name}/seed{cfg.seed}/{origin}';out.mkdir(parents=True,exist_ok=True)
    identity={'config':dataclasses.asdict(cfg),'origin':origin,'steps':list(steps),'code':code_hash(),'data':Data().fingerprint}
    if (out/'complete.json').exists():assert read_json(out/'complete.json')['identity']==identity;return
    start=time.perf_counter();bank=Bank(Data(),origin,cfg,'cuda');model=Model(cfg).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
    rows=[];torch.cuda.reset_peak_memory_stats();losses=[];plan=read_json(ROOT/'protocol.json')
    with Budget(ROOT/'runs/budget.json','search') as budget:
        for step in range(1,max(steps)+1):
            budget.check()
            if sum(budget.state['charged_seconds'].values())/3600-plan['previous_charged_hours']>=plan['new_round_gpu_cap_hours']:
                raise RuntimeError('Registered new-round GPU wall-time limit reached')
            model.train();ids=torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda')
            b=bank.batch(ids);opt.zero_grad(set_to_none=True);value=loss(model(b),b,cfg,bank.scales)
            assert torch.isfinite(value);value.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            losses.append(float(value.detach()))
            if step in steps:
                p=infer(model,bank);np.save(out/f'prediction{step:04}.npy',p)
                torch.save({'config':dataclasses.asdict(cfg),'state_dict':model.cpu().state_dict(),'identity':identity,'step':step},out/f'step{step:04}.pt');model.cuda()
                torch.cuda.synchronize();row={'step':step,'loss':float(np.mean(losses)),'seconds':time.perf_counter()-start};rows.append(row)
                print('NEURAL',cfg.name,origin,cfg.seed,row,flush=True)
    write_json(out/'complete.json',{'identity':identity,'history':rows,'parameters':sum(p.numel() for p in model.parameters()),
                                  'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'seconds':time.perf_counter()-start})
    del model,bank;gc.collect();torch.cuda.empty_cache()


def configurations():
    return [Config(kind=k,lookback=l,metric_weight=m) for k in ['cycle_lstm','cycle_mlp','core_lstm','core_mlp'] for l in [144,288] for m in [.25]]


def verify():
    torch.set_num_threads(4);seed_all(42);data=Data();cfg=Config(lookback=144);bank=Bank(data,576,cfg,'cuda')
    changed=Data();changed.values[576:]*=100;other=Bank(changed,576,cfg,'cuda')
    assert torch.equal(bank.z,other.z) and torch.equal(bank.base,other.base)
    assert torch.equal(bank.batch(None,True)['future_phase'][...,0],bank.batch(None,True)['future_phase'][...,-1])
    model=Model(cfg).cuda();ids=torch.tensor([0],device='cuda');b=bank.batch(ids)
    # A fixed tiny batch must have an improving finite training objective.
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    model.eval();first=float(loss(model(b),b,cfg,bank.scales).detach());trajectory=[];model.train()
    for _ in range(80):
        opt.zero_grad();v=loss(model(b),b,cfg,bank.scales);v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();trajectory.append(float(v.detach()))
    model.eval();last=float(loss(model(b),b,cfg,bank.scales).detach());assert last<first*.8,(first,last)
    p=infer(model,bank);q=infer(model,other);np.testing.assert_array_equal(p,q)
    out=ROOT/'runs';out.mkdir(exist_ok=True);path=out/'smoke.pt';torch.save(model.state_dict(),path)
    restored=Model(cfg).cuda();restored.load_state_dict(torch.load(path,weights_only=True));np.testing.assert_array_equal(p,infer(restored,bank))
    write_json(out/'verification.json',{'prefix_invariance':True,'step289_phase_checked':True,'reload_exact':True,'first_loss':first,'last_loss':last,
        'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name()})
    print('VERIFIED',first,last,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['verify','screen','train']);parser.add_argument('--config',type=int,default=0)
    parser.add_argument('--origins',type=int,nargs='+',default=DEV);parser.add_argument('--steps',type=int,nargs='+',default=[100,300,600]);parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.mode=='verify':
        with Budget(ROOT/'runs/budget.json','verify'):verify()
    else:
        configs=configurations() if args.mode=='screen' else [configurations()[args.config]]
        for cfg in configs:
            cfg.seed=args.seed
            for origin in args.origins:train(cfg,origin,args.steps)
