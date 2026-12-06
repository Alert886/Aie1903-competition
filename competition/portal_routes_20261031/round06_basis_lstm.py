"""Random-weight small LSTM with bounded low-rank seasonal residuals."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import time,gc,dataclasses
import torch
from torch import nn
import scratch_core as core
import pure_routes as pure
from robust_lstm_round import setup
from round06_protocol import *

ARMS=['harmonic1','harmonic3','frozen_harmonic3'];SEEDS=[42,1903];STEPS=[250,500]

class BasisLSTM(nn.Module):
    def __init__(self,arm):
        super().__init__();self.order=1 if arm=='harmonic1' else 3
        self.embedding=nn.Embedding(CELLS,4);self.projection=nn.Linear(60,32)
        self.lstm=nn.LSTM(32,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(38,32),nn.Tanh(),nn.Dropout(.1),nn.Linear(32,2+2*self.order))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        if arm.startswith('frozen'):
            for module in [self.embedding,self.projection,self.lstm]:
                for parameter in module.parameters():parameter.requires_grad_(False)
    def forward(self,b):
        x=b['x'];n,c,l=x.shape
        history=torch.cat([x[...,None],torch.cat([b['clock'],b['global']],-1)[:,None].expand(-1,c,-1,-1)],-1)
        features=history.reshape(n*c,l//12,60);h=self.lstm(torch.tanh(self.projection(features)))[0][:,-1]
        context=torch.cat([h.reshape(n,c,32),self.embedding.weight[None].expand(n,-1,-1),x.mean(-1,keepdim=True),x.std(-1,unbiased=False,keepdim=True)],-1)
        coefficient=self.head(context)
        phase=torch.atan2(b['future'][...,0],b['future'][...,1])
        basis=[torch.ones_like(phase),torch.exp(-torch.arange(289,device=x.device)/72.)[None].expand(n,-1)]
        for k in range(1,self.order+1):basis.extend([torch.sin(k*phase),torch.cos(k*phase)])
        correction=.5*torch.tanh(torch.einsum('nck,nhk->nch',coefficient,torch.stack(basis,-1)))
        point=torch.expm1((b['base']+correction).clamp(0,23))
        return point,coefficient

def loss(model,b,bank):
    point,coefficient=model(b)
    return pure.metric_terms(point,b,bank.scales)+.02*coefficient.square().mean()

def predict(model,bank):
    model.eval()
    with torch.inference_mode():return model(bank.batch(predict=True))[0][0].T.double().cpu().numpy()

def main():
    register();setup();out=OUT/'pure';out.mkdir(exist_ok=True)
    reg=dict(source=sha(__file__),core=sha(ROOT/'scratch_core.py'),runtime=sha(ROOT/'strict_replay_probe.py'),arms=ARMS,seeds=SEEDS,steps=STEPS,
        hidden=32,patch=12,lr=.001,weight_decay=.01,coefficient_penalty=.02,log_residual_cap=.5,pretrained=False)
    path=out/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    d=Data();cfg=core.Config(cells=CELLS,seasonal='smooth')
    checks=[]
    for o in ORIGINS:
        bank=core.Bank(d,o,cfg,'cuda')
        for arm in ARMS:
            for seed in SEEDS:
                folder=out/arm/f's{seed}'/str(o);folder.mkdir(parents=True,exist_ok=True)
                identity=dict(registration=sha(path),origin=o,arm=arm,seed=seed)
                if (folder/'complete.json').exists():assert read(folder/'complete.json')['identity']==identity;continue
                core.runtime(seed);m=BasisLSTM(arm).cuda();optimizer=torch.optim.AdamW(filter(lambda p:p.requires_grad,m.parameters()),lr=.001,weight_decay=.01)
                fixed=bank.batch(torch.tensor(np.linspace(0,len(bank.origins)-2,8).astype(int),device='cuda'))
                hist=[];tick=time.perf_counter()
                for step in range(1,501):
                    m.train();b=bank.batch(torch.randint(len(bank.origins)-1,(4,),device='cuda'));optimizer.zero_grad();value=loss(m,b,bank)
                    assert torch.isfinite(value);value.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                    if step not in STEPS:continue
                    p=predict(m,bank);np.save(folder/f'prediction{step}.npy',p)
                    torch.save(dict(state_dict=m.state_dict(),arm=arm,origin=o,seed=seed,step=step),folder/f'step{step}.pt')
                    rng=torch.random.get_rng_state();crng=torch.cuda.get_rng_state();fresh=BasisLSTM(arm).cuda();fresh.load_state_dict(torch.load(folder/f'step{step}.pt',weights_only=True)['state_dict'])
                    np.testing.assert_array_equal(p,predict(fresh,bank));del fresh;torch.random.set_rng_state(rng);torch.cuda.set_rng_state(crng)
                    with torch.inference_mode():fixedloss=float(loss(m,fixed,bank))
                    hist.append(dict(step=step,fixed_training_loss=fixedloss,seconds=time.perf_counter()-tick))
                if o==576 and seed==42:
                    changed=Data();changed.values[o:]=1e12;other=core.Bank(changed,o,cfg,'cuda');np.testing.assert_array_equal(p,predict(m,other))
                    altered={k:v.clone() if torch.is_tensor(v) else v for k,v in fixed.items()};altered['y'].masked_fill_(~altered['mask'].expand_as(altered['y']),1e10)
                    with torch.inference_mode():torch.testing.assert_close(loss(m,fixed,bank),loss(m,altered,bank),rtol=0,atol=0)
                    checks.append(dict(arm=arm,prefix_invariant=True,masked_labels_invariant=True));del other
                write(folder/'complete.json',dict(identity=identity,history=hist,reload_exact=True,parameters=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)))
                print('BASIS06',TRACK,arm,seed,o,hist,flush=True);del m,optimizer
        del bank;gc.collect();torch.cuda.empty_cache()
    # A cached rerun must not erase evidence when all checked runs were skipped.
    if checks:
        previous=read(out/'checks.json') if (out/'checks.json').exists() else []
        merged={row['arm']:row for row in previous+checks}
        write(out/'checks.json',list(merged.values()))
    rows=[]
    for arm in ARMS:
        for step in STEPS:
            name=f'{arm}_{step}';folder=out/'ensemble'/name;folder.mkdir(parents=True,exist_ok=True);ps={};pure_scores=[];old_scores=[]
            for o in ORIGINS:
                p=np.mean([np.load(out/arm/f's{s}'/str(o)/f'prediction{step}.npy') for s in SEEDS],axis=0);np.save(folder/f'pure_{o}.npy',p)
                b=baseline(o);ps[o]=b+.2*np.clip(p-b,-.25*b,.25*b)
                if o<1728:
                    pure_scores.append(evaluate(d,o,p));old_scores.append(evaluate(d,o,np.load(RUN/'robust_lstm_20261101/ensemble/control_500'/f'pure_{o}.npy')))
            rows.append(save('pure/ensemble/'+name,ps,pure_vs_previous=compare(pure_scores,old_scores)))
    write(out/'result.json',dict(rows=rows))

if __name__=='__main__':main()
