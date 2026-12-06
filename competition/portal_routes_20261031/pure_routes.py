"""Track-sized reruns of legacy scratch mechanisms. No foundation predictions read."""
import argparse,copy,dataclasses,gc,inspect,time,traceback
import torch
from torch import nn
from torch.nn import functional as F
from common import *
import scratch_core as core
from pure_vendor import shape,modular,bottleneck,event,alignment,horizon,joint,ssl,skip,mixup,refine,midband

@dataclasses.dataclass
class Config(core.Config):
    kind:str='core'
    objective:str='original'
    recipe:str='none'
    strength:float=0.
    layers:int=1
    recent:int=288
    revin:bool=True
    decomposition:bool=True
    spatial:bool=True
    attention:bool=True
    sampling:str='iid'
    anchor:str='daily'
    expert:str='log'
    smoothing:int=1
    pretrain_steps:int=0
    mask_ratio:float=.4
    supervised_mask:bool=False
    decoder:str='segment'
    bound:float=0.
    trend:bool=False
    loss_recipe:str='control'
    mid_weight:float=0.
    bias_weight:float=0.
    early:bool=False
    partial:bool=True

def configurations():
    b=Config(cells=CELLS,head='normal',peers=True,prior=.5)
    rows=[]
    def add(name,**kw):rows.append(dataclasses.replace(b,name=name,**kw))
    for layers in [1,2]:add(f'standard_lstm_l{layers}',kind='standard',head='point',layers=layers,prior=0.,objective='mse')
    for kind in ['standard','core']:
        for length in [144,288]:
            for width in [64,128]:
                for layers in [1,2]:
                    for lr in [3e-4,1e-3]:
                        add(f'search_{kind}_{length}_{width}_{layers}_{lr}',kind=kind,head='point' if kind=='standard' else 'normal',
                            lookback=length,width=width,layers=layers,lr=lr,prior=0. if kind=='standard' else .5,objective='mse' if kind=='standard' else 'original')
    for k in ['lstm','mlstm','transformer','mixer']:
        add('modular_'+k,kind=k,head='point',layers=2,multiscale=k!='mixer',objective='mse')
    for key in ['revin','decomposition','spatial','attention','multiscale']:
        add('ablate_'+key,kind='lstm',head='point',layers=2,objective='mse',**{key:False})
    for obj in ['mse','huber','frequency','pinball','balanced','midband']:
        add('loss_'+obj,objective=obj)
    for length in [144,288]:
        for width in [64,256]:add(f'context{length}_width{width}',lookback=length,width=width)
    add('asinh_point',head='point',transform='asinh',objective='balanced')
    add('raw_scaled',kind='raw',head='point',objective='balanced')
    add('sqrt_mse',head='point',transform='sqrt',objective='mse')
    add('sqrt_balanced',head='point',transform='sqrt',objective='balanced')
    for length in [96,144]:
        for early in [False,True]:add(f'early_{length}_{early}',head='point',lookback=length,early=early,objective='mse')
    add('complete_labels',head='point',partial=False,objective='mse')
    add('recent144',recent=144);add('recent72',recent=72)
    add('no_embedding',recipe='no_embedding')
    for k in ['scale','decoder']:add('skip_'+k,kind='skip',recipe=k)
    for a in ['daily','recent','shrunk']:
        for e in ['log','mean','gate']:
            for sm in [1,13]:add(f'shape_{a}_{e}_{sm}',kind='shape',head='point',width=64,anchor=a,expert=e,smoothing=sm,seasonal='raw',lr=3e-4)
    for rho in [.02,.05]:add(f'sam_{rho}',recipe='sam',strength=rho)
    add('ema',recipe='ema');add('swa',recipe='swa')
    for r in ['random02','similar02','similar08']:add('mixup_'+r,recipe=r)
    for pre in [0,200,600]:add(f'ssl_{pre}',kind='ssl',pretrain_steps=pre)
    add('ssl_masked',kind='ssl',supervised_mask=True)
    add('head_finetune',recipe='head_finetune',lr=3e-5)
    for k in ['isotropic','orthogonal']:
        for v in [.03,.3]:add(f'lowrank_{k}_{v}',recipe=k,strength=v)
    for v in [0.,.1]:add(f'joint_target_{v}',recipe='joint',strength=v)
    for v in [0.,.03,.1]:add(f'origin_consistency_{v}',recipe='consistency',sampling='paired',strength=v)
    add('paired_sampling',sampling='paired');add('iid_sampling',sampling='iid')
    add('population_denominator',recipe='population')
    add('horizon_pcgrad',recipe='pcgrad');add('horizon_sum',recipe='horizon_sum')
    for v in [0.,.01,.1]:add(f'bottleneck_{v}',kind='bottleneck',strength=v)
    add('shape_time',recipe='shape_time',strength=.1)
    for r in ['single_residual','event_all','event_selective']:add(r,kind='event',recipe=r)
    add('frozen_event',kind='event',recipe='event_selective',sampling='iid',objective='frozen_event')
    for decoder in ['segment','smooth']:
        for prior in [0.,.5,1.]:add(f'refine_{decoder}_{prior}',kind='refine',head='point',width=64,decoder=decoder,prior=prior,bound=1. if prior else 0.)
    add('refine_trend',kind='refine',head='point',width=64,decoder='smooth',prior=.5,bound=1.,trend=True)
    for recipe in ['mid025','mid075','mid150','mid075_bias025','mid075_asym040','mid075_smooth_bias025','balanced075_bias025']:
        for head in ['point','mq','normal']:
            add(f'mid_{head}_{recipe}',recipe='midband',head=head,prior=0. if head=='point' else .5,loss_recipe=recipe,
                mid_weight=.25 if recipe=='mid025' else 1.5 if recipe=='mid150' else .75,bias_weight=.25 if 'bias025' in recipe else 0.)
    if TRACK=='grid273':add('hurdle_zero',kind='hurdle')
    return rows

# Explicit adapted core forward, preserving the encoder while changing only recent statistics.
_source=inspect.getsource(core.Model.forward)
_source=_source.replace("wm=x.mean(-1,keepdim=True);ws=x.std(-1,keepdim=True,unbiased=False)","wm=x[...,-cfg.recent:].mean(-1,keepdim=True);ws=x[...,-cfg.recent:].std(-1,keepdim=True,unbiased=False)")
_ns=vars(core).copy();exec('class Recent(core.Model):\n'+_source,dict(_ns,core=core),_ns);Recent=_ns['Recent']

class Recurrent(Recent):
    def __init__(self,cfg):
        super().__init__(cfg)
        if cfg.layers>1:self.lstm=nn.LSTM(cfg.width,cfg.width,num_layers=cfg.layers,batch_first=True,dropout=cfg.dropout)

class Standard(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;self.encoder=nn.LSTM(1,cfg.width,num_layers=cfg.layers,batch_first=True);self.head=nn.Linear(cfg.width,289)
    def forward(self,b):
        n,c,l=b['x'].shape;h=self.encoder(b['x'].reshape(n*c,l,1))[0][:,-1]
        return {'point':self.head(h).reshape(n,c,289)*b['sd'][None,:,None]+b['mu'][None,:,None]}

class Modular(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        c=modular.Config(kind=cfg.kind,lookback=cfg.lookback,hidden=cfg.width,layers=cfg.layers,patch=cfg.patch,
            revin=cfg.revin,decomposition=cfg.decomposition,spatial=cfg.spatial,attention=cfg.attention,multiscale=cfg.multiscale)
        self.network=modular.Forecaster(c)
    def forward(self,b):
        n,c,l=b['x'].shape
        def expand(t):return t[:,None].expand(-1,c,*t.shape[1:]).reshape(n*c,*t.shape[1:])
        future=torch.cat([b['future'],torch.linspace(0,1,289,device=b['x'].device)[None,:,None].expand(n,-1,-1)],-1)
        x=dict(x=b['x'].reshape(n*c,l),clock=expand(b['clock']),global_=expand(b['global']),
            cell=torch.arange(c,device=b['x'].device).repeat(n),future=expand(future),
            std=b['sd'].repeat(n),mean=b['mu'].repeat(n),base=b['base'].reshape(n*c,289))
        x['global']=x.pop('global_')
        if self.cfg.spatial:x['cross']=expand(b['x'].transpose(1,2))
        return {'point':self.network(x).reshape(n,c,289)}

class RawBank(core.Bank):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw);self.scale=self.raw.mean(0).clamp_min(1);self.enc=self.raw/self.scale
        self.mu=self.enc.mean(0);self.sd=self.enc.std(0,unbiased=False).clamp_min(.1);self.z=(self.enc-self.mu)/self.sd
        # Original Bank bases are log1p because cfg.transform remains log.
        self.base=torch.expm1(self.base)/self.scale[None,:,None]

class FlexibleBank(core.Bank):
    """Actual target transforms and early/complete-window controls, never padded labels."""
    def __init__(self,data,cutoff,cfg,device,training=True):
        raw=data.values[:cutoff].copy();self.cfg=cfg;self.cutoff=cutoff;self.device=device
        scale=np.maximum(np.median(raw,axis=0),1.) if cfg.transform=='asinh' else np.ones(raw.shape[1])
        def encode(a):
            if cfg.transform=='sqrt':return np.sqrt(a)
            return np.arcsinh(a/scale) if cfg.transform=='asinh' else np.log1p(a)
        enc=encode(raw);mu=enc.mean(0);sd=enc.std(0).clip(.1)
        start=cfg.lookback if cfg.early else max(288,cfg.lookback)
        stop=cutoff if cfg.partial else cutoff-288
        self.origins=list(range(start,stop,6)) if training else [];self.origins.append(cutoff)
        def base(o):
            a=[]
            for h in range(289):
                ix=np.arange(o+h-288,-1,-288);ix=ix[ix<o]
                a.append(np.expm1(np.log1p(raw[ix] if len(ix) else raw[:o]).mean(0)))
            return np.array(a)
        bases=np.stack([base(o) for o in self.origins]);be=encode(bases)
        if cfg.seasonal=='smooth':be=core.smooth(be)
        t=lambda a:torch.tensor(a,device=device,dtype=torch.float32)
        self.raw=t(raw);self.enc=t(enc);self.mu=t(mu);self.sd=t(sd);self.z=t((enc-mu)/sd);self.scale=t(scale)
        self.base=t(be).transpose(1,2);self.clock=t(data.clock[:cutoff+289]);z=(enc-mu)/sd
        self.globalstats=t(np.column_stack([z.mean(1),z.std(1)]));self.os=torch.tensor(self.origins,device=device)
        self.h=torch.arange(289,device=device);self.back=torch.arange(-cfg.lookback,0,device=device);self.hw=t(np.ones(289));self.scales=None
        if training:
            grid=np.array(self.origins[:-1])[:,None]+np.arange(289);mask=grid<cutoff
            y=raw[grid.clip(0,cutoff-1)][mask];p=bases[:-1][mask];self.scales=metrics(y,p)
            e=(encode(p)-encode(y))/sd;self.scales['pinball']=float(np.maximum(-cfg.quantile*e,(1-cfg.quantile)*e).mean())
            self.hw=t(len(mask)/mask.sum(0).clip(1))

class Refine(refine.Model):
    def forward(self,b):return {'point':super().forward(b)}

class Hurdle(core.Model):
    def __init__(self,cfg):
        super().__init__(cfg);self.zero=nn.Linear(cfg.width,1);self.norm.register_forward_hook(self._hook)
    def _hook(self,m,i,o):self.hidden=o
    def forward(self,b):
        out=super().forward(b);n,c,_=b['x'].shape
        logits=F.interpolate(self.zero(self.hidden).transpose(1,2),size=289,mode='linear',align_corners=True).reshape(n,c,289)
        pred=torch.expm1(out['point'].clamp(0,23))*logits.sigmoid()
        return dict(out,point=torch.log1p(pred),zero_logits=logits)

_BANKS={}
def make(cfg,data,origin,cache=False):
    banktype={'shape':shape.Bank,'event':event.Bank,'ssl':ssl.Bank,'raw':RawBank}.get(cfg.kind,core.Bank)
    if cfg.transform!='log' or cfg.early or not cfg.partial:banktype=FlexibleBank
    key=(origin,cfg.lookback,cfg.transform,cfg.seasonal,cfg.quantile)
    if cache and banktype is core.Bank:
        if key not in _BANKS:_BANKS[key]=banktype(data,origin,cfg,'cuda')
        bank=copy.copy(_BANKS[key]);bank.scales=dict(bank.scales);bank.cfg=cfg
    else:bank=banktype(data,origin,cfg,'cuda')
    types={'standard':Standard,'lstm':Modular,'mlstm':Modular,'transformer':Modular,'mixer':Modular,'shape':shape.Model,
        'bottleneck':bottleneck.Model,'ssl':ssl.Model,'raw':Recurrent,'hurdle':Hurdle,'refine':Refine}
    if cfg.kind=='event':m=event.Model(cfg,cfg.recipe)
    elif cfg.kind=='skip':m=(skip.ScaleSkip if cfg.recipe=='scale' else skip.DecoderSkip)(cfg)
    else:m=types.get(cfg.kind,Recurrent)(cfg)
    if cfg.recipe=='no_embedding':m.embedding.weight.data.zero_();m.embedding.weight.requires_grad_(False)
    if cfg.recipe=='joint':
        m.auxiliary=joint.JointTargetRepresentation(cfg.seed);m.norm.register_forward_hook(lambda mod,args,out:setattr(m,'hidden',out))
    return bank,m.cuda()

def decoded(out,b,cfg):
    if cfg.kind=='shape':return out['prediction']
    if cfg.kind=='raw':return out['point'].clamp_min(0)*b['scale'][None,:,None]
    if cfg.transform=='asinh':return torch.sinh(out['point'].clamp(0,15))*b['scale'][None,:,None]
    if cfg.transform=='sqrt':return out['point'].clamp_min(0).square()
    return torch.expm1(out['point'].clamp(0,23))

def metric_terms(p,b,scales,mass=None):
    w=b['weight'];e=p-b['y'];a=e.abs();den=w.sum()*p.shape[1]
    if mass is not None:den=mass['point']*p.shape[0]
    terms=[(a*w).sum()/den/max(scales['MAE'],1e-6),torch.sqrt((e.square()*w).sum()/den+1)/max(scales['RMSE'],1e-6)]
    for key,mask in [(KEYS[2],b['y']>0),(KEYS[3],b['y']>=THRESHOLDS[0]),(KEYS[4],b['y']>=THRESHOLDS[1])]:
        sub=w*mask;d=sub.sum() if mass is None else mass[key]*p.shape[0]
        terms.append((a/b['y'].clamp_min(1)*sub).sum()/d.clamp_min(1)*100/max(scales[key],1e-6))
    return torch.stack(terms).mean()

def objective(out,b,cfg,bank):
    if cfg.kind=='shape':out=dict(out,point=torch.log1p(out['prediction']))
    if cfg.kind=='event':return event.loss_parts(out,b,cfg,bank.scales,cfg.recipe)[0]
    if cfg.recipe=='midband':return midband.loss(out,b,cfg,bank.scales)
    err=(out['point']-b['target'])/b['sd'][None,:,None];w=b['weight'];den=w.sum()*err.shape[1]
    mean=lambda v:(v*w).sum()/den
    obj=cfg.objective
    if obj=='mse':v=mean(err.square())
    elif obj=='huber':v=mean(F.huber_loss(err,torch.zeros_like(err),reduction='none'))
    elif obj=='frequency':
        pieces=[]
        for j in range(len(err)):
            valid=int(b['mask'][j,0].sum());pieces.append(torch.fft.rfft(err[j,:,:valid],norm='ortho').abs().mean())
        v=.8*mean(err.square())+.2*torch.stack(pieces).mean()
    elif obj=='pinball':v=mean(torch.maximum(-.45*err,.55*err))
    elif obj=='balanced':v=metric_terms(decoded(out,b,cfg),b,bank.scales)
    elif obj=='midband':
        v=core.loss(out,b,cfg,bank.scales);weight=w*((b['y']>=THRESHOLDS[0])&(b['y']<THRESHOLDS[1]))
        v=v+.2*(err.square()*weight).sum()/weight.sum().clamp_min(1)
    elif cfg.recipe=='population':
        den=bank.mass['point']*len(err);z=(b['target']-out['location'])/out['sigma']
        v=((.5*z.square()+torch.log(out['sigma']/b['sd'][None,:,None]))*w).sum()/den+cfg.metric_weight*metric_terms(decoded(out,b,cfg),b,bank.scales,bank.mass)
    else:v=core.loss(out,b,cfg,bank.scales)
    if cfg.kind=='bottleneck':v=v+cfg.strength*out['latent_kl']
    if cfg.kind=='hurdle':v=v+.1*mean(F.binary_cross_entropy_with_logits(out['zero_logits'],(b['y']>0).float(),reduction='none'))
    return v

def prediction(model,bank,cfg):
    model.eval()
    with torch.inference_mode():b=bank.batch(predict=True);p=decoded(model(b),b,cfg).squeeze(0).T.double().cpu().numpy()
    assert p.shape==(289,CELLS) and np.isfinite(p).all() and (p>=0).all()
    return p

def train(cfg,origin,steps=(100,250,500),namespace='pure_routes'):
    out=RUN/f'{namespace}/{cfg.name}/s{cfg.seed}/{origin}';out.mkdir(parents=True,exist_ok=True)
    sources=[ROOT/'pure_routes.py',ROOT/'scratch_core.py',*sorted((ROOT/'pure_vendor').glob('*.py'))]
    identity=dict(config=dataclasses.asdict(cfg),origin=origin,steps=list(steps),data=Data().fingerprint,sources={p.name:sha(p) for p in sources})
    if (out/'complete.json').exists():assert read(out/'complete.json')['identity']==identity;return
    core.runtime(cfg.seed);data=Data();bank,m=make(cfg,data,origin,cache=True);start=time.perf_counter()
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,m.parameters()),lr=cfg.lr,weight_decay=.01)
    banks=[bank]
    if cfg.recipe=='midband':
        grid=bank.os[:-1,None]+bank.h;visible=grid<origin;truth=bank.raw[grid.clamp_max(origin-1)]
        pred=torch.expm1(bank.base[:-1]).transpose(1,2);relative=(pred-truth).abs()/truth.clamp_min(1)
        for key,mask in [('group_low',(truth>0)&(truth<THRESHOLDS[0])),('group_mid',(truth>=THRESHOLDS[0])&(truth<THRESHOLDS[1])),('group_high',truth>=THRESHOLDS[1])]:
            selected=visible[...,None]&mask;bank.scales[key]=max(float(relative[selected].mean()) if selected.any() else 0.,1e-4)
    if cfg.recipe in ['random02','similar02','similar08']:
        for panel in range(1,4):
            matrix,_=mixup.matrix(data.values[:origin],cfg.recipe,cfg.seed,origin,panel)
            banks.append(core.Bank(mixup.augmented(data,origin,matrix),origin,cfg,'cuda'))
    if cfg.recipe=='population':
        grid=bank.os[:-1,None]+bank.h;weights=(grid<origin)*bank.hw;truth=bank.raw[grid.clamp_max(origin-1)]
        bank.mass={'point':weights.sum()*CELLS/len(grid)}
        for key,mask in [(KEYS[2],truth>0),(KEYS[3],truth>=THRESHOLDS[0]),(KEYS[4],truth>=THRESHOLDS[1])]:bank.mass[key]=(weights*mask.sum(-1)).sum()/len(grid)
    if cfg.recipe=='joint':auxopt=torch.optim.AdamW(m.auxiliary.parameters(),lr=cfg.lr,weight_decay=.01);baseparams=[p for n,p in m.named_parameters() if not n.startswith('auxiliary.')];opt=torch.optim.AdamW(baseparams,lr=cfg.lr,weight_decay=.01)
    if cfg.kind=='ssl' and cfg.pretrain_steps:
        for _ in range(cfg.pretrain_steps):
            b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'));mask=ssl.mask_patches(b['history'].shape,cfg.patch,cfg.mask_ratio,'cuda')
            opt.zero_grad();v=m.reconstruct(b,mask)[0];v.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    if cfg.objective=='frozen_event':
        for _ in range(100):
            b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'));o=m(b)
            opt.zero_grad();v=core.loss(dict(o,point=o['base_point']),b,cfg,bank.scales);v.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        for name,p in m.named_parameters():p.requires_grad_(name.startswith(('classifier.','amplitude.')))
        opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,m.parameters()),lr=cfg.lr,weight_decay=.01)
    average=None;average_n=0;hist=[]
    for step in range(1,max(steps)+1):
        m.train();active=banks[step%len(banks)]
        if cfg.objective=='frozen_event':m.eval();m.classifier.train();m.amplitude.train()
        if cfg.sampling=='paired':
            first=torch.randint(len(active.origins)-3,(max(1,cfg.windows//2),),device='cuda');ids=torch.stack([first,first+2],1).flatten()
        else:ids=torch.randint(len(active.origins)-1,(cfg.windows,),device='cuda')
        b=active.batch(ids)
        if cfg.kind=='bottleneck':m.set_noise_seed(cfg.seed*100000+step)
        if cfg.recipe=='head_finetune' and step==101:
            for name,p in m.named_parameters():p.requires_grad_('head' in name)
            opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,m.parameters()),lr=cfg.lr,weight_decay=.01)
        def closure():
            if cfg.kind=='ssl' and cfg.supervised_mask:
                o=m(b,ssl.mask_patches(b['history'].shape,cfg.patch,cfg.mask_ratio,'cuda'))
            else:o=m(b)
            v=objective(o,b,cfg,bank)
            if cfg.recipe in ['isotropic','orthogonal']:
                r=(o['location']-b['base'])/b['sd'][None,:,None]
                if cfg.recipe=='orthogonal':
                    with torch.no_grad():basis=torch.linalg.svd(b['x'].transpose(1,2),full_matrices=False).Vh[:,:8].transpose(1,2)
                    r=r-basis@(basis.transpose(1,2)@r)
                v=v+cfg.strength*(r.square()*b['weight']).sum()/(b['weight'].sum()*CELLS)
            if cfg.recipe=='consistency' and cfg.strength:
                pieces=[]
                for j in range(0,len(ids)-1,2):
                    shift=int(active.os[ids[j+1]]-active.os[ids[j]]);visible=min(289-shift,origin-int(active.os[ids[j+1]]))
                    if visible>0:pieces.append(((o['point'][j,:,shift:shift+visible]-o['point'][j+1,:,:visible])/b['sd'][:,None]).square().mean())
                if pieces:v=v+cfg.strength*torch.stack(pieces).mean()
            return v,o
        opt.zero_grad(set_to_none=True);rng=torch.cuda.get_rng_state();v,o=closure();assert torch.isfinite(v)
        if cfg.recipe=='joint':
            parts=m.auxiliary.losses(m.hidden,b)
            # Isolated parameter groups, auxiliary target never used for inference.
            auxopt.zero_grad();main=torch.autograd.grad(v,baseparams,retain_graph=True,allow_unused=True)
            av=parts['reconstruction']+cfg.strength*parts['alignment'];ag=torch.autograd.grad(av,baseparams+list(m.auxiliary.parameters()),allow_unused=True)
            for p,g,a in zip(baseparams,main,ag):p.grad=(torch.zeros_like(p) if g is None else g)+(torch.zeros_like(p) if a is None else a)
            for p,g in zip(m.auxiliary.parameters(),ag[len(baseparams):]):p.grad=g
            nn.utils.clip_grad_norm_(baseparams,1.,error_if_nonfinite=True);nn.utils.clip_grad_norm_(m.auxiliary.parameters(),1.,error_if_nonfinite=True);opt.step();auxopt.step()
        elif cfg.recipe in ['pcgrad','horizon_sum']:
            params=[p for p in m.parameters() if p.requires_grad];surrogates=horizon.horizon_surrogates(o,b,cfg,bank.scales)
            grads=[torch.autograd.grad(x,params,retain_graph=i<2) for i,x in enumerate(surrogates)]
            chosen,_,_=horizon.combine_gradients(grads,cfg.recipe=='pcgrad',cfg.seed+step)
            for p,g in zip(params,chosen):p.grad=g
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        elif cfg.recipe=='shape_time':
            params=[p for p in m.parameters() if p.requires_grad];aux=alignment.auxiliary(o['point'],b)[0]
            g=torch.autograd.grad(v,params,retain_graph=True);a=torch.autograd.grad(aux,params)
            chosen,_=alignment.mixed_gradients(g,a,cfg.strength)
            for p,x in zip(params,chosen):p.grad=x
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        else:
            v.backward()
            if cfg.recipe=='sam':
                original={n:p.detach().clone() for n,p in m.named_parameters()};norm=torch.sqrt(sum(p.grad.square().sum() for p in m.parameters() if p.grad is not None)).clamp_min(1e-12)
                with torch.no_grad():
                    for p in m.parameters():
                        if p.grad is not None:p.add_(p.grad,alpha=float(cfg.strength/norm))
                opt.zero_grad();torch.cuda.set_rng_state(rng);second,_=closure();second.backward()
                with torch.no_grad():
                    for n,p in m.named_parameters():p.copy_(original[n])
            nn.utils.clip_grad_norm_(filter(lambda p:p.requires_grad,m.parameters()),1.,error_if_nonfinite=True);opt.step()
        if cfg.recipe in ['ema','swa'] and step>=50 and (cfg.recipe=='ema' or step%10==0):
            state=m.state_dict();average_n+=1;alpha=.02 if cfg.recipe=='ema' else 1/average_n
            if average is None:average={k:v.detach().clone() for k,v in state.items()}
            else:
                for k in average:average[k].lerp_(state[k],alpha)
        if step in steps:
            current=copy.deepcopy(m.state_dict()) if average is not None else None
            if average is not None:m.load_state_dict(average)
            p=prediction(m,bank,cfg);np.save(out/f'prediction{step}.npy',p)
            torch.save(dict(state_dict=m.state_dict(),config=dataclasses.asdict(cfg),step=step,origin=origin),out/f'step{step}.pt')
            # Exact same-device replay from serialized state.
            m.load_state_dict(torch.load(out/f'step{step}.pt',weights_only=True)['state_dict']);np.testing.assert_array_equal(p,prediction(m,bank,cfg))
            if current is not None:m.load_state_dict(current)
            row=dict(step=step,loss=float(v.detach()),seconds=time.perf_counter()-start);hist.append(row);print(TRACK,cfg.name,origin,row,flush=True)
    write(out/'complete.json',dict(identity=identity,history=hist,reload_exact=True,parameters=sum(p.numel() for p in m.parameters())))
    del bank,m,opt,banks;gc.collect();torch.cuda.empty_cache()

def screen(names=None,steps=(100,250,500)):
    rows=[];d=Data();refs=[evaluate(d,o,seasonal(d.values,o)) for o in DEV]
    cfgs=[c for c in configurations() if names is None or c.name in names]
    for cfg in cfgs:
        try:
            for origin in DEV:train(cfg,origin,steps)
            for step in steps:
                scores=[evaluate(d,o,np.load(RUN/f'pure_routes/{cfg.name}/s{cfg.seed}/{o}/prediction{step}.npy')) for o in DEV]
                rows.append(dict(route=cfg.name,step=step,**compare(scores,refs)))
        except Exception as e:
            write(RUN/f'pure_routes/{cfg.name}/failure.json',dict(error=repr(e),traceback=traceback.format_exc()));print('ROUTE_FAILED',cfg.name,traceback.format_exc(),flush=True);gc.collect();torch.cuda.empty_cache()
    rows.sort(key=lambda x:-x['gain_percent']);write(RUN/'pure_routes_screen.json',rows)
    print('PURE_ROUTES_DONE',TRACK,len(rows),flush=True)

def verify():
    """One forward/backward per mechanism; unknown padded labels must have zero effect."""
    core.runtime();rows=[]
    selected=[];seen=set()
    for c in configurations():
        signature=(c.kind,c.objective,c.recipe,c.transform,c.recent,c.early,c.partial)
        if signature not in seen:selected.append(c);seen.add(signature)
    for cfg in selected:
        cfg.windows=1
        try:
            bank,m=make(cfg,Data(),720);m.train()
            if cfg.recipe=='midband':bank.scales.update(group_low=1.,group_mid=1.,group_high=1.)
            if cfg.kind=='bottleneck':m.set_noise_seed(123)
            b=bank.batch(torch.tensor([len(bank.origins)-2],device='cuda'))
            rng=torch.cuda.get_rng_state();out=m(b);v=objective(out,b,cfg,bank) if cfg.recipe!='population' else core.loss(out,b,cfg,bank.scales)
            assert torch.isfinite(v);v.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
            changed={k:t.clone() if isinstance(t,torch.Tensor) else t for k,t in b.items()}
            for key in ['target','y']:changed[key]=changed[key].masked_fill(~b['mask'].expand_as(changed[key]),1e4)
            torch.cuda.set_rng_state(rng)
            v2=objective(m(changed),changed,cfg,bank) if cfg.recipe!='population' else core.loss(m(changed),changed,cfg,bank.scales)
            torch.testing.assert_close(v,v2,rtol=0,atol=0)
            # Prefix-only model inputs and all extra Bank fields remain invariant.
            changed_data=Data();changed_data.values[720:]=1e8
            other,_=make(cfg,changed_data,720)
            np.testing.assert_array_equal(prediction(m,bank,cfg),prediction(m,other,cfg))
            rows.append(dict(route=cfg.name,passed=True));print('CHECK_OK',TRACK,cfg.name,flush=True)
            del bank,m,other;gc.collect();torch.cuda.empty_cache()
        except Exception as e:
            rows.append(dict(route=cfg.name,passed=False,error=repr(e),traceback=traceback.format_exc()));print('CHECK_FAILED',cfg.name,traceback.format_exc(),flush=True)
    write(RUN/'pure_routes_checks.json',rows)
    assert all(r['passed'] for r in rows),'Failed mechanism check; do not launch full screen'

def smoke():
    rows=[]
    for cfg in configurations():
        try:
            train(cfg,720,(3,),'pure_smoke');rows.append(dict(route=cfg.name,passed=True))
        except Exception as e:
            rows.append(dict(route=cfg.name,passed=False,error=repr(e),traceback=traceback.format_exc()));print('SMOKE_FAILED',cfg.name,traceback.format_exc(),flush=True)
            gc.collect();torch.cuda.empty_cache()
    write(RUN/'pure_smoke.json',rows);assert all(r['passed'] for r in rows),'Training smoke failure'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['screen','list','verify','smoke']);p.add_argument('--routes',nargs='+');p.add_argument('--steps',nargs='+',type=int,default=[100,250,500]);a=p.parse_args()
    if a.mode=='list':print(json.dumps([dataclasses.asdict(c) for c in configurations()],indent=2))
    elif a.mode=='verify':verify()
    elif a.mode=='smoke':smoke()
    else:screen(a.routes,tuple(a.steps))
