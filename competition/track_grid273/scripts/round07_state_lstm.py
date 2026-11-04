"""From-scratch state-aware LSTM. No foundation outputs enter this trainer.

Two fixed ablations: state auxiliary supervision, and a state-gated low-flow
head. All losses see only labels strictly before the requested forecast origin.
"""
import argparse, copy, dataclasses, gc, time, inspect, textwrap
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import scratch_core as core
import pure_routes as pure
from common import *

OUT=RUN/'round07_20261102'
ORIGINS=[576,720,864,1008,1152,1439]
STEPS=[250,500]

_INTERPOLATION={}
def linear289(x):
    """align_corners=True interpolation via deterministic matrix multiplication."""
    key=(x.shape[-1],str(x.device),x.dtype)
    if key not in _INTERPOLATION:
        positions=np.linspace(0,x.shape[-1]-1,289);left=np.floor(positions).astype(int)
        right=np.minimum(left+1,x.shape[-1]-1);fraction=positions-left
        matrix=np.zeros((x.shape[-1],289),dtype=np.float32)
        np.add.at(matrix,(left,np.arange(289)),1-fraction)
        np.add.at(matrix,(right,np.arange(289)),fraction)
        _INTERPOLATION[key]=torch.tensor(matrix,device=x.device,dtype=x.dtype)
    return x@_INTERPOLATION[key]

# Preserve the existing backbone and change only its unsupported CUDA backward.
_source=textwrap.dedent(inspect.getsource(core.Model.forward))
_old="F.interpolate(raw,size=289,mode='linear',align_corners=True)"
assert _source.count(_old)==1
_scope=dict(vars(core),linear289=linear289)
exec(_source.replace(_old,'linear289(raw)'),_scope)
backbone_forward=_scope['forward']

def config(arm,seed):
    return pure.Config(cells=CELLS,name=arm,width=64,head='point',transform='sqrt',
        peers=True,prior=.5,dropout=.2,lr=3e-4,windows=4,seed=seed,objective='balanced')

class StateBank(pure.FlexibleBank):
    def batch(self,ids=None,predict=False):
        if predict:ids=torch.tensor([len(self.origins)-1],device=self.device)
        b=super().batch(ids,predict=predict)
        b['history_raw']=self.raw[self.os[ids,None]+self.back].transpose(1,2)
        return b

class StateModel(core.Model):
    def __init__(self,cfg,arm):
        super().__init__(cfg);self.arm=arm
        self.norm.register_forward_hook(lambda mod,args,out:setattr(self,'hidden',out))
        self.state_features=nn.Sequential(nn.Linear(9,cfg.width),nn.Tanh())
        self.state_head=nn.Linear(cfg.width,4)
        self.low_head=nn.Linear(cfg.width,1)
        nn.init.zeros_(self.low_head.weight);nn.init.zeros_(self.low_head.bias)

    def forward(self,b):
        normal=backbone_forward(self,b)['point'].clamp_min(0).square()
        n,c,l=b['x'].shape
        history=b['history_raw']
        low,high=THRESHOLDS
        stats=[]
        for length in [12,72,288]:
            recent=history[...,-min(length,l):]
            stats.extend([(recent==0).float().mean(-1),(recent<low).float().mean(-1)])
        stats.extend([torch.log1p(history[...,-12:].mean(-1))/np.log1p(high),
            torch.log1p(history[...,-72:].mean(-1))/np.log1p(high),
            torch.log1p(history[...,-1])/np.log1p(high)])
        state=self.hidden+self.state_features(torch.stack(stats,-1)).reshape(n*c,1,-1)
        def expand(head):
            v=head(state).transpose(1,2)
            return linear289(v).transpose(1,2).reshape(n,c,289,-1)
        logits=expand(self.state_head);prob=logits.softmax(-1)
        seasonal=b['base'].clamp_min(0).square()
        low_raw=torch.expm1((torch.log1p(seasonal)+2*expand(self.low_head)[...,0].tanh()).clamp(0,np.log1p(low)))
        # Distinguish exact zero, small positive values, and normal/high states.
        mixed=prob[...,1]*low_raw+(prob[...,2]+prob[...,3])*normal
        pred=mixed if self.arm=='state_dual' else normal
        return dict(prediction=pred,normal=normal,low=low_raw,logits=logits,prob=prob)

def make(arm,origin,seed,data=None):
    cfg=config(arm,seed);data=Data() if data is None else data
    bank=StateBank(data,origin,cfg,'cuda')
    return cfg,bank,StateModel(cfg,arm).cuda()

def metric_parts(pred,b,scales):
    w=b['weight'];y=b['y'];e=pred-y;den=w.sum()*CELLS
    terms=[(e.abs()*w).sum()/den/max(scales['MAE'],1e-6),
        torch.sqrt((e.square()*w).sum()/den+1)/max(scales['RMSE'],1e-6)]
    for key,mask in [(KEYS[2],y>0),(KEYS[3],y>=THRESHOLDS[0]),(KEYS[4],y>=THRESHOLDS[1])]:
        sub=w*mask
        terms.append((e.abs()/y.clamp_min(1e-6)*sub).sum()/sub.sum().clamp_min(1)*100/max(scales[key],1e-6))
    return torch.stack(terms)

def objective(out,b,bank,arm):
    y=b['y'];w=b['weight'];den=w.sum()*CELLS
    target=(y>0).long()+(y>=THRESHOLDS[0]).long()+(y>=THRESHOLDS[1]).long()
    ce=F.cross_entropy(out['logits'].reshape(-1,4),target.reshape(-1),reduction='none').reshape_as(y)
    # Explicit normal-flow protection; the low-flow branch must earn its place.
    weights=torch.tensor([1.5,1.5,.5,1.5,1.5],device=y.device)
    loss=(metric_parts(out['prediction'],b,bank.scales)*weights).sum()/weights.sum()+.1*(ce*w).sum()/den
    if arm=='state_dual':
        positive=(y>0)&(y<THRESHOLDS[0]);sub=w*positive
        low_loss=F.smooth_l1_loss(torch.log1p(out['low']),torch.log1p(y),reduction='none')
        normal_sub=w*(y>=THRESHOLDS[0])
        normal_error=(out['normal'].clamp_min(1e-6).sqrt()-y.sqrt())/b['sd'][None,:,None]
        loss=loss+.05*(low_loss*sub).sum()/sub.sum().clamp_min(1)+.05*(normal_error.square()*normal_sub).sum()/normal_sub.sum().clamp_min(1)
    return loss

def infer(model,bank):
    model.eval()
    with torch.no_grad():out=model(bank.batch(predict=True))
    p=out['prediction'].squeeze(0).T.double().cpu().numpy()
    probs=out['prob'].squeeze(0).permute(1,0,2).double().cpu().numpy()
    assert p.shape==(289,CELLS) and np.isfinite(p).all() and (p>=0).all()
    np.testing.assert_allclose(probs.sum(-1),1,atol=2e-7)
    return p,probs

def verify():
    core.runtime(42);torch.use_deterministic_algorithms(True)
    test=torch.randn(3,4,73,device='cuda')
    torch.testing.assert_close(linear289(test),F.interpolate(test,size=289,mode='linear',align_corners=True),rtol=1e-5,atol=1e-6)
    cfg,b,m=make('state_dual',720,42)
    other=Data();other.values[720:]=1e12
    altered=StateBank(other,720,cfg,'cuda')
    np.testing.assert_array_equal(infer(m,b)[0],infer(m,altered)[0])
    batch=b.batch(torch.tensor([len(b.origins)-2],device='cuda'));m.eval()
    original=objective(m(batch),batch,b,'state_dual')
    changed={k:v.clone() if torch.is_tensor(v) else v for k,v in batch.items()}
    changed['y'].masked_fill_(~batch['mask'].expand_as(changed['y']),1e6)
    torch.testing.assert_close(original,objective(m(changed),changed,b,'state_dual'),rtol=0,atol=0)
    batch=b.batch(torch.tensor([0],device='cuda'));opt=torch.optim.AdamW(m.parameters(),lr=.001)
    first=float(objective(m(batch),batch,b,'state_dual').detach())
    m.train()
    for _ in range(60):
        opt.zero_grad();v=objective(m(batch),batch,b,'state_dual');v.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    m.eval();last=float(objective(m(batch),batch,b,'state_dual').detach());assert last<first*.95,(first,last)
    np.testing.assert_array_equal(b.base[-1,:,0].cpu(),b.base[-1,:,288].cpu()) if cfg.seasonal!='smooth' else None
    np.testing.assert_array_equal(seasonal(Data().values,720)[0],seasonal(Data().values,720)[288])
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/'checks.json',dict(prefix_invariant=True,masked_label_invariant=True,lag289=True,
        fixed_batch_loss=[first,last],torch=str(torch.__version__),gpu=torch.cuda.get_device_name()))
    print('CHECKS_OK',TRACK,first,last,flush=True)

def train(arm,origin,seed):
    path=OUT/'pure'/arm/f's{seed}'/str(origin);path.mkdir(parents=True,exist_ok=True)
    cfg=config(arm,seed);identity=dict(config=dataclasses.asdict(cfg),origin=origin,steps=STEPS,
        source=sha(__file__),dependencies={f:sha(ROOT/f) for f in ['common.py','scratch_core.py','pure_routes.py']},data=Data().fingerprint)
    if (path/'complete.json').exists():assert read(path/'complete.json')['identity']==identity;return
    core.runtime(seed);torch.use_deterministic_algorithms(True)
    cfg,bank,m=make(arm,origin,seed);opt=torch.optim.AdamW(m.parameters(),lr=cfg.lr,weight_decay=.03)
    average=None;history=[];tick=time.perf_counter()
    for step in range(1,max(STEPS)+1):
        m.train();batch=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
        opt.zero_grad(set_to_none=True);v=objective(m(batch),batch,bank,arm);assert torch.isfinite(v)
        v.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step>=50:
            if average is None:average=copy.deepcopy(m.state_dict())
            else:
                with torch.no_grad():
                    for k,t in m.state_dict().items():average[k].lerp_(t,.02)
        if step%50==0:print('TRAIN07',TRACK,arm,seed,origin,step,round(float(v.detach()),5),round(time.perf_counter()-tick,1),flush=True)
        if step in STEPS:
            state=copy.deepcopy(m.state_dict());m.load_state_dict(average)
            p,prob=infer(m,bank);np.save(path/f'prediction{step}.npy',p);np.save(path/f'prob{step}.npy',prob)
            torch.save(dict(state_dict=m.state_dict(),config=dataclasses.asdict(cfg),origin=origin,step=step,arm=arm),path/f'step{step}.pt')
            m.load_state_dict(torch.load(path/f'step{step}.pt',weights_only=True)['state_dict'])
            np.testing.assert_array_equal(p,infer(m,bank)[0])
            row=dict(step=step,seconds=time.perf_counter()-tick,batch_loss=float(v.detach()),scores=evaluate(Data(),origin,p) if origin+289<=1728 else None)
            history.append(row);write(path/'curve.json',history);m.load_state_dict(state)
    write(path/'complete.json',dict(identity=identity,history=history,reload_exact=True,parameters=sum(p.numel() for p in m.parameters())))
    del m,bank,opt,average;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');ap.add_argument('--arm',choices=['state_aux','state_dual'],default='state_aux')
    ap.add_argument('--origins',default=','.join(map(str,ORIGINS)));ap.add_argument('--seed',type=int,default=42);args=ap.parse_args()
    if args.check:verify()
    else:
        for origin in map(int,args.origins.split(',')):train(args.arm,origin,args.seed)
