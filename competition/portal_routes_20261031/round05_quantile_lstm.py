"""From-scratch ordered-quantile LSTM; no pretrained predictions in training."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import dataclasses,gc,time,copy
import torch
from torch import nn
from torch.nn import functional as F
import pure_routes as pure
import scratch_core as core
from robust_lstm_round import setup
from distribution_decision_round import prefix_scales,decision
from round05_protocol import *

ARMS=['point_log','quantile_log','quantile_sqrt']
SEEDS=[42,1903]
STEPS=[250,500,1000]
DIRECTORY=OUT/'pure'

def configuration(arm,seed):
    return pure.Config(cells=CELLS,name=arm,kind='core',head='point',width=64 if TRACK=='cell30' else 128,
        transform='sqrt' if arm.endswith('sqrt') else 'log',prior=1. if TRACK=='cell30' else .5,
        objective='balanced',seed=seed,peers=True,lr=1e-4)

class OrderedLSTM(pure.Recurrent):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.head[-1]=nn.Linear(cfg.width,9)
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():self.head[-1].bias[1:].fill_(-1.)
        self.head.register_forward_hook(self.capture)
    def capture(self,module,args,output):self.head_values=output
    def forward(self,b):
        center=super().forward(b)['point'];n,c,l=b['x'].shape
        raw=F.interpolate(self.head_values.transpose(1,2),size=289,mode='linear',align_corners=True)
        raw=raw.transpose(1,2).reshape(n,c,289,9)
        spread=b['x'].std(-1,keepdim=True,unbiased=False).clamp_min(.1)*b['sd'][None,:,None]
        widths=F.softplus(raw[...,1:])*spread[...,None]
        lower=center[...,None]-widths[...,:4].cumsum(-1)
        upper=center[...,None]+widths[...,4:].cumsum(-1)
        q=torch.cat([lower.flip(-1),center[...,None],upper],-1)
        return dict(point=.5*(q[...,3]+q[...,4]),quantiles=q)

def raw_values(v,cfg):
    return v.clamp_min(0).square() if cfg.transform=='sqrt' else torch.expm1(v.clamp(0,23))

def objective(out,b,cfg,bank,arm):
    if arm=='point_log':return pure.objective(out,b,cfg,bank)
    levels=torch.arange(1,10,device=b['x'].device,dtype=b['x'].dtype)/10
    error=(out['quantiles']-b['target'][...,None])/b['sd'][None,:,None,None]
    pin=torch.maximum(-levels*error,(1-levels)*error)
    den=b['weight'].sum()*CELLS*9
    primary=(pin*b['weight'][...,None]).sum()/den/max(bank.scales['pinball'],1e-6)
    # One fixed auxiliary objective, not fitted to any validation or portal score.
    raw_q=raw_values(out['quantiles'],cfg)
    return primary+.2*pure.metric_terms(.5*(raw_q[...,3]+raw_q[...,4]),b,bank.scales)

def predict(model,bank,cfg,arm):
    model.eval()
    with torch.inference_mode():
        out=model(bank.batch(predict=True))
        if arm=='point_log':p=raw_values(out['point'],cfg)[0].T.double().cpu().numpy();return p,None
        q=raw_values(out['quantiles'],cfg)[0].permute(2,1,0).double().cpu().numpy()
        assert q.shape==(9,289,CELLS) and (np.diff(q,axis=0)>=-1e-6).all()
        return .5*(q[3]+q[4]),q

def model_for(cfg,arm):return (pure.Recurrent(cfg) if arm=='point_log' else OrderedLSTM(cfg)).cuda()

def verify():
    d=Data();core.runtime(42);cfg=configuration('quantile_log',42)
    bank,_=pure.make(cfg,d,720);model=model_for(cfg,'quantile_log')
    changed=Data();changed.values[720:]=1e12;other,_=pure.make(cfg,changed,720)
    np.testing.assert_array_equal(predict(model,bank,cfg,'quantile_log')[1],predict(model,other,cfg,'quantile_log')[1])
    b=bank.batch(torch.tensor([0,len(bank.origins)-2],device='cuda'));model.eval()
    out=model(b);before=objective(out,b,cfg,bank,'quantile_log')
    changed_b={k:v.clone() if torch.is_tensor(v) else v for k,v in b.items()}
    changed_b['target'].masked_fill_(~b['mask'].expand_as(b['target']),1000)
    changed_b['y'].masked_fill_(~b['mask'].expand_as(b['y']),1e10)
    torch.testing.assert_close(before,objective(out,changed_b,cfg,bank,'quantile_log'),rtol=0,atol=0)
    initial=float(before.detach());opt=torch.optim.AdamW(model.parameters(),lr=.002)
    model.train()
    for _ in range(80):
        opt.zero_grad();value=objective(model(b),b,cfg,bank,'quantile_log');value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    model.eval();last=float(objective(model(b),b,cfg,bank,'quantile_log').detach())
    assert last<initial*.95,(initial,last)
    write(DIRECTORY/'checks.json',dict(prefix_invariant=True,masked_labels_invariant=True,
        ordered_quantiles=True,small_batch_loss=[initial,last],source=sha(__file__)))
    print('QUANTILE_CHECKS',TRACK,initial,last,flush=True)
    del bank,model,opt,other;gc.collect();torch.cuda.empty_cache()

def train(bank,arm,o,seed):
    cfg=configuration(arm,seed);folder=DIRECTORY/arm/f's{seed}'/str(o);folder.mkdir(parents=True,exist_ok=True)
    identity=dict(registration=sha(DIRECTORY/'registration.json'),arm=arm,origin=o,seed=seed)
    if (folder/'complete.json').exists():assert read(folder/'complete.json')['identity']==identity;return
    core.runtime(seed);model=model_for(cfg,arm);opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
    history=[];tick=time.perf_counter()
    for step in range(1,max(STEPS)+1):
        model.train();b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
        opt.zero_grad(set_to_none=True);value=objective(model(b),b,cfg,bank,arm);assert torch.isfinite(value)
        value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step not in STEPS:continue
        p,q=predict(model,bank,cfg,arm);np.save(folder/f'prediction{step}.npy',p)
        if q is not None:np.save(folder/f'quantiles{step}.npy',q)
        torch.save(dict(state_dict=model.state_dict(),config=dataclasses.asdict(cfg),arm=arm,step=step,origin=o),folder/f'step{step}.pt')
        rng=torch.random.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
        fresh=model_for(cfg,arm);fresh.load_state_dict(torch.load(folder/f'step{step}.pt',weights_only=True)['state_dict'])
        pp,qq=predict(fresh,bank,cfg,arm);np.testing.assert_array_equal(p,pp)
        if q is not None:np.testing.assert_array_equal(q,qq)
        del fresh;torch.random.set_rng_state(rng);torch.cuda.set_rng_state(cuda_rng)
        history.append(dict(step=step,loss=float(value.detach()),seconds=time.perf_counter()-tick))
        print('QUANTILE_LSTM',TRACK,arm,seed,o,step,history[-1]['seconds'],flush=True)
    write(folder/'complete.json',dict(identity=identity,history=history,reload_exact=True))
    del model,opt;gc.collect();torch.cuda.empty_cache()

def analyze():
    d=Data();rows=[]
    for arm in ARMS:
        for step in STEPS:
            for head in (['point'] if arm=='point_log' else ['q45','risk','mixture_risk']):
                name=f'{arm}_{step}_{head}';folder=DIRECTORY/'ensemble'/name;folder.mkdir(parents=True,exist_ok=True)
                scores=[];refs=[];fixed={}
                for o in ORIGINS:
                    paths=[DIRECTORY/arm/f's{s}'/str(o) for s in SEEDS]
                    if arm=='point_log':p=np.mean([np.load(x/f'prediction{step}.npy') for x in paths],axis=0)
                    else:
                        qs=[np.load(x/f'quantiles{step}.npy') for x in paths];q=np.mean(qs,axis=0)
                        if head=='q45':p=.5*(q[3]+q[4])
                        else:
                            scale,freq=prefix_scales(d.values[:o]);p=decision(np.concatenate(qs) if head=='mixture_risk' else q,scale,freq)
                    np.save(folder/f'pure_{o}.npy',p)
                    b=baseline(o);fixed[o]=b+.2*np.clip(p-b,-.25*b,.25*b)
                    np.save(folder/f'prediction_{o}.npy',fixed[o])
                    if o<1728:
                        scores.append(evaluate(d,o,p));refs.append(evaluate(d,o,np.load(RUN/'robust_lstm_20261101/ensemble/control_500'/f'pure_{o}.npy')))
                row=dict(name=name,pure_vs_previous=compare(scores,refs),fixed_fusion=result(fixed))
                rows.append(row);print('PURE05_RESULT',TRACK,name,row,flush=True)
    write(DIRECTORY/'result.json',dict(rows=rows,warning='Exposed history; pure scores and hybrid gains have different references.'))

def main():
    register();DIRECTORY.mkdir(parents=True,exist_ok=True)
    reg=dict(source=sha(__file__),runtime_source=sha(ROOT/'strict_replay_probe.py'),arms=ARMS,seeds=SEEDS,checkpoints=STEPS,
        configs={a:dataclasses.asdict(configuration(a,42)) for a in ARMS},pretrained=False,
        ordered_quantile_levels=[i/10 for i in range(1,10)],loss='pinball +0.2 normalized five-metric point loss',
        protocol=sha(OUT/'protocol.json'),exposed_history=True)
    path=DIRECTORY/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    setup()
    if not (DIRECTORY/'checks.json').exists():verify()
    # Reuse data banks for matching transforms, but initialize each model independently.
    d=Data()
    for o in ORIGINS:
        banks={}
        for arm in ARMS:
            cfg=configuration(arm,42)
            if cfg.transform not in banks:
                bank,unused=pure.make(cfg,d,o);banks[cfg.transform]=bank;del unused
            for seed in SEEDS:train(banks[cfg.transform],arm,o,seed)
        del banks;gc.collect();torch.cuda.empty_cache()
    analyze()

if __name__=='__main__':main()
