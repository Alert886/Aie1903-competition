"""Pure LSTM objective refinement. Labels define auxiliary training groups only."""
import argparse,dataclasses,gc,hashlib,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'lstm_accuracy_next'
sys.path.insert(0,str(PREVIOUS))
from accuracy import Config as BaseConfig,Model,Bank,Data,runtime,infer,seasonal,sha,read_json,write_json,metrics,loss as base_loss

@dataclasses.dataclass
class Config(BaseConfig):
    loss_recipe:str='control'
    mid_weight:float=0.
    bias_weight:float=0.

RECIPES=['control','mid025','mid075','mid150','mid075_bias025','mid075_asym040','mid075_smooth_bias025','balanced075_bias025']

def configurations():
    out=[]
    for head in ['point','mq','normal']:
        for recipe in RECIPES:
            weight=0. if recipe=='control' else (.25 if recipe=='mid025' else 1.5 if recipe=='mid150' else .75)
            out.append(Config(name=f'{head}_{recipe}',head=head,peers=True,prior=0. if head=='point' else .5,
                loss_recipe=recipe,mid_weight=weight,bias_weight=.25 if 'bias025' in recipe else 0.))
    return out

def training_scales(bank):
    s=dict(bank.scales)
    n=float(np.minimum(bank.cutoff-np.array(bank.origins[:-1]),289).sum()*217)
    n3=s['M3_n'];n6=s['M6_n']
    s['group_low']=max((s['MAPE']*n-s['M3']*n3)/max(n-n3,1)/100,1e-4)
    s['group_mid']=max((s['M3']*n3-s['M6']*n6)/max(n3-n6,1)/100,1e-4)
    s['group_high']=max(s['M6']/100,1e-4)
    return s

def group_reduce(value,visible):
    # Each window-cell sample is normalized by its own visible label count.
    count=visible.sum(-1);valid=count>0
    per_sample=(value*visible).sum(-1)/count.clamp_min(1)
    return (per_sample*valid).sum()/valid.sum().clamp_min(1)

def group_bias(relative,visible,scale):
    count=visible.sum(-1);valid=count>0
    mean=(relative*visible).sum(-1)/count.clamp_min(1)
    penalty=(mean/scale).square()
    return (penalty*valid).sum()/valid.sum().clamp_min(1)

def loss(out,b,cfg,scales):
    original=base_loss(out,b,cfg,scales)
    if cfg.loss_recipe=='control':return original
    pred=torch.expm1(out['point'].clamp(0,23));relative=(pred-b['y'])/b['y']
    visible=b['mask'].expand_as(b['y'])
    groups=[visible & (b['y']<3e5),visible & (b['y']>=3e5) & (b['y']<1e6),visible & (b['y']>=1e6)]
    middle=groups[1]
    if 'asym040' in cfg.loss_recipe:cost=2*torch.maximum(.6*relative,-.4*relative)
    elif 'smooth' in cfg.loss_recipe or 'balanced' in cfg.loss_recipe:cost=torch.sqrt(relative.square()+.1**2)-.1
    else:cost=relative.abs()
    if 'balanced' in cfg.loss_recipe:
        terms=[];weights=[]
        for group,key in zip(groups,['group_low','group_mid','group_high']):
            terms.append(group_reduce(cost,group)/scales[key]);weights.append(group.any().to(relative.dtype))
        weights=torch.stack(weights);aux=(torch.stack(terms)*weights).sum()/weights.sum().clamp_min(1)
    else:aux=group_reduce(cost,middle)/scales['group_mid']
    return original+cfg.mid_weight*aux+cfg.bias_weight*group_bias(relative,middle,scales['group_mid'])

def source_hash():
    paths=[Path(__file__),ROOT/'protocol.json',PREVIOUS/'accuracy.py',ROOT.parent/'lstm_pure_next/pure_lstm.py',ROOT.parent/'lstm_scratch/lstm_lab/core.py']
    return hashlib.sha256(''.join(sha(p) for p in paths).encode()).hexdigest()

class Ledger:
    def __enter__(self):
        self.p=ROOT/'runs/budget.json';self.state=read_json(self.p) if self.p.exists() else {'cap_seconds':7200,'charged_seconds':0.,'events':[]}
        self.start=time.perf_counter();return self
    def check(self):
        if self.state['charged_seconds']+time.perf_counter()-self.start>=7200:raise RuntimeError('Pure midband GPU budget reached')
    def __exit__(self,typ,value,tb):
        seconds=time.perf_counter()-self.start;self.state['charged_seconds']+=seconds
        self.state['events'].append({'seconds':seconds,'complete':typ is None,'utc_epoch':time.time()});write_json(self.p,self.state)

def train(cfg,origin,steps=(100,250,500,1000)):
    runtime(cfg.seed);data=Data();folder=ROOT/f'runs/models/{cfg.name}/seed{cfg.seed}/{origin}';folder.mkdir(parents=True,exist_ok=True)
    identity={'config':dataclasses.asdict(cfg),'origin':origin,'steps':list(steps),'source':source_hash(),'data':data.fingerprint}
    if (folder/'complete.json').exists():assert read_json(folder/'complete.json')['identity']==identity;return
    with Ledger() as ledger:
        bank=Bank(data,origin,cfg,'cuda');bank.scales=training_scales(bank);model=Model(cfg).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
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
        cfg=Config(head=head,peers=True,width=64,loss_recipe='balanced075_bias025',mid_weight=.75,bias_weight=.25);bank=Bank(data,576,cfg,device);changed=Data();changed.values[576:]*=99;other=Bank(changed,576,cfg,device)
        bank.scales=training_scales(bank);model=Model(cfg).to(device);b=bank.batch(torch.tensor([0],device=device));opt=torch.optim.AdamW(model.parameters(),lr=.002)
        model.eval();first=float(loss(model(b),b,cfg,bank.scales).detach());model.train()
        # Masked future dummy values must not affect any objective recipe.
        original_batch=bank.batch(torch.tensor([len(bank.origins)-2],device=device))
        perturbed={k:v.clone() for k,v in original_batch.items()}
        hidden=~original_batch['mask'].expand_as(original_batch['y'])
        perturbed['y'][hidden]=1e9;perturbed['target'][hidden]=20.
        for recipe in configurations():
            recipe.head=head
            model.eval();output=model(original_batch)
            torch.testing.assert_close(loss(output,original_batch,recipe,bank.scales),loss(output,perturbed,recipe,bank.scales),rtol=0,atol=0)
        empty=torch.zeros_like(original_batch['y'],dtype=torch.bool)
        assert group_reduce(original_batch['y'],empty)==0 and group_bias(original_batch['y'],empty,1.)==0
        model.train()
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
