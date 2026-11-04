"""Five independently trained Cell30 loss specialists; raw public data only."""
import os
os.environ['TRACK']='cell30';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from common import *
import argparse,copy,dataclasses,inspect,textwrap,time
import torch
from torch import nn
import scratch_core as core

OUT=ROOT.parent/'round27_cell30_20261103';ORIGINS=[576,720,864,1008,1152,1439];ALL=ORIGINS+[1728]
TASKS=['mae','rmse','mape','masked300k','masked1m'];KEY=dict(zip(TASKS,KEYS))
FLOORS=dict(mae=0.,rmse=0.,mape=0.,masked300k=3e5,masked1m=1e6)
_INTERP={}
def linear289(x):
    key=(x.shape[-1],str(x.device),x.dtype)
    if key not in _INTERP:
        with torch.inference_mode(False),torch.no_grad():
            eye=torch.eye(x.shape[-1],dtype=x.dtype)[None]
            _INTERP[key]=torch.nn.functional.interpolate(eye,size=289,mode='linear',align_corners=True)[0].to(x.device)
    return x@_INTERP[key]
_scope=dict(vars(core),linear289=linear289)
exec(textwrap.dedent(inspect.getsource(core.Model.forward)).replace("F.interpolate(raw,size=289,mode='linear',align_corners=True)",'linear289(raw)'),_scope)
forward=_scope['forward']

def runtime(seed):
    core.runtime(seed);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)

class Specialist(core.Model):
    def __init__(self,cfg,task):super().__init__(cfg);self.task=task
    def forward(self,b):return FLOORS[self.task]+forward(self,b)['point'].clamp(-12,23).exp()

def objective(p,b,task,scales):
    y=b['y'];w=b['weight'].expand_as(y);e=(p-y).abs()
    if task=='mae':return (e*w).sum()/w.sum()/scales['MAE']
    if task=='rmse':return (e.square()*w).sum()/w.sum()/scales['RMSE']**2
    mask=(y>0) if task=='mape' else y>=FLOORS[task];w=w*mask
    return (e/y.clamp_min(1)*w).sum()/w.sum().clamp_min(1)

def infer(model,bank):
    model.eval()
    with torch.inference_mode():p=model(bank.batch(predict=True))[0].T.double().cpu().numpy()
    assert p.shape==(289,30) and np.isfinite(p).all() and p.min()>=FLOORS[model.task]
    return p

def bank_for(d,o,cfg,task):
    bank=core.Bank(d,o,cfg,'cuda');floor=FLOORS[task]
    if floor:bank.base=(bank.base.exp()-floor).clamp_min(floor*.1).log()
    return bank

def train(task,seed):
    d=Data();cfg=core.Config(cells=30,width=64,head='point',peers=True,prior=1.,dropout=.15,lr=3e-4,windows=4,seed=seed)
    for o in ALL:
        folder=OUT/f'lstm/{task}/s{seed}/{o}';folder.mkdir(parents=True,exist_ok=True)
        identity=dict(config=dataclasses.asdict(cfg),task=task,origin=o,source=sha(__file__),core=sha(ROOT/'scratch_core.py'),data=d.fingerprint,steps=[300,600])
        if (folder/'complete.json').exists():assert read(folder/'complete.json')['identity']==identity;continue
        tick=time.monotonic();runtime(seed);bank=bank_for(d,o,cfg,task);m=Specialist(cfg,task).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=cfg.lr,weight_decay=.01)
        if o==576:
            batch=bank.batch(torch.tensor([0],device='cuda'));m.eval();m.lstm.train()
            before=float(objective(m(batch),batch,task,bank.scales).detach())
            altered={k:v.clone() if torch.is_tensor(v) else v for k,v in batch.items()};altered['y'].masked_fill_(~altered['mask'].expand_as(altered['y']),1e10)
            torch.testing.assert_close(objective(m(batch),batch,task,bank.scales),objective(m(altered),altered,task,bank.scales),rtol=0,atol=0)
            for _ in range(25):
                opt.zero_grad();v=objective(m(batch),batch,task,bank.scales);v.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
            after=float(objective(m(batch),batch,task,bank.scales).detach());assert after<before
            other=copy.deepcopy(d);other.values[o:]=1e12;bb=bank_for(other,o,cfg,task)
            np.testing.assert_array_equal(infer(m,bank),infer(m,bb));del bb
            write(folder/'learning_check.json',dict(before=before,after=after,invisible_labels=True,future_prefix=True))
            runtime(seed);m=Specialist(cfg,task).cuda();opt=torch.optim.AdamW(m.parameters(),lr=cfg.lr,weight_decay=.01)
        ema=None;curve=[];n=len(bank.origins)-1
        for step in range(1,601):
            edges=np.linspace(0,n,cfg.windows+1).astype(int)
            ids=torch.tensor([np.random.randint(l,max(l+1,r)) for l,r in zip(edges[:-1],edges[1:])],device='cuda')
            batch=bank.batch(ids);m.train();opt.zero_grad(set_to_none=True);v=objective(m(batch),batch,task,bank.scales)
            assert torch.isfinite(v);v.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
            if step>=50:
                if ema is None:ema=copy.deepcopy(m.state_dict())
                else:
                    with torch.no_grad():
                        for k,value in m.state_dict().items():ema[k].lerp_(value,.03)
            if step%100==0:curve.append(dict(step=step,loss=float(v.detach()),seconds=time.monotonic()-tick))
            if step in [300,600]:
                raw=copy.deepcopy(m.state_dict());m.load_state_dict(ema);p=infer(m,bank)
                np.save(folder/f'prediction{step}.npy',p)
                torch.save(dict(state_dict=m.state_dict(),config=dataclasses.asdict(cfg),task=task,step=step,origin=o),folder/f'weights{step}.pt')
                m.load_state_dict(torch.load(folder/f'weights{step}.pt',weights_only=True)['state_dict']);np.testing.assert_array_equal(p,infer(m,bank))
                m.load_state_dict(raw);print('SPECIALIST27',task,seed,o,step,curve[-1],flush=True)
        write(folder/'complete.json',dict(identity=identity,curve=curve,reload_exact=True,seconds=time.monotonic()-tick,parameters=sum(p.numel() for p in m.parameters())))
        del bank,m,opt,ema;torch.cuda.empty_cache()
    print('TASK_SEED_COMPLETE',task,seed,flush=True)

def empirical(v,o,radius):
    v=v[:o];order=np.argsort(v,axis=0,kind='stable');values=np.take_along_axis(v,order,axis=0)
    masks=[np.ones_like(values),np.where(values>0,1/np.maximum(values,1),0),
        np.where(values>=3e5,1/np.maximum(values,1),0),np.where(values>=1e6,1/np.maximum(values,1),0)]
    result={k:[] for k in TASKS};cells=np.arange(30)
    for h in range(288):
        dist=abs(order%288-(o+h)%288);dist=np.minimum(dist,288-dist)
        weights=np.maximum(1-dist/(radius+1),0)+8/o
        result['rmse'].append((weights*values).sum(0)/weights.sum(0))
        for name,mask in zip(['mae','mape','masked300k','masked1m'],masks):
            w=weights*mask;total=w.sum(0);ix=(w.cumsum(0)<total[None]/2).sum(0).clip(0,o-1)
            result[name].append(np.where(total>0,np.maximum(values[ix,cells],FLOORS[name]),FLOORS[name]))
    return {k:np.stack(a+[a[0]]) for k,a in result.items()}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=TASKS);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.task:train(a.task,a.seed)
    else:
        for task in TASKS:
            for seed in [42,1903]:train(task,seed)
