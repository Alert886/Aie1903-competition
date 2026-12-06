"""Grid273 MAPE-only forecasting. Public training data only; no portal calls.

MAPE is evaluated only on y>0. Other metrics are reported, not selection guards.
The zero forecast has exactly 100% MAPE and is an explicit sanity baseline.
"""
import argparse,copy,dataclasses,gc,time
import numpy as np
import torch
from torch import nn
from common import *
import scratch_core as core
from round07_state_lstm import backbone_forward,linear289

assert TRACK=='grid273','Run in a separate process with TRACK=grid273.'
OUT=RUN/'round08_mape_20261102'
ORIGINS=[576,720,864,1008,1152,1439]
STEPS=[250,750,1500]

def weighted_median(values,weights):
    order=np.argsort(values,axis=0);v=np.take_along_axis(values,order,axis=0);w=np.take_along_axis(weights,order,axis=0)
    total=w.sum(0);idx=(w.cumsum(0)<total[None]/2).sum(0).clip(0,len(values)-1)
    result=v[idx,np.arange(values.shape[1])];result[total==0]=0
    return result

def statistical(data,o,radius=None,prior=0):
    raw=data.values[:o];weights=np.divide(1.,raw,out=np.zeros_like(raw),where=raw>0)
    global_value=weighted_median(raw,weights)
    if radius is None:return np.broadcast_to(global_value,(289,CELLS)).copy()
    phase=np.arange(o)%288;outputs=[]
    for h in range(289):
        distance=np.abs(phase-(o+h)%288);distance=np.minimum(distance,288-distance);idx=distance<=radius
        values=raw[idx];w=weights[idx]*(1-distance[idx,None]/(radius+1))
        if prior:
            values=np.vstack([values,global_value]);pw=np.divide(prior,global_value,out=np.zeros_like(global_value),where=global_value>0);w=np.vstack([w,pw])
        outputs.append(weighted_median(values,w))
    return np.stack(outputs)

def stats_run():
    d=Data();rows=[]
    for name,radius,prior in [('global_wmedian',None,0),('clock0',0,0),('clock6_prior8',6,8),('clock12_prior8',12,8),('clock36_prior16',36,16)]:
        scores=[];folder=OUT/'statistics'/name;folder.mkdir(parents=True,exist_ok=True)
        for o in ORIGINS+[1728]:
            pred=statistical(d,o,radius,prior);np.save(folder/f'prediction_{o}.npy',pred)
            if o!=1728:scores.append(dict(origin=o,**evaluate(d,o,pred)))
        row=dict(name=name,radius=radius,prior=prior,mean_mape=float(np.mean([s['MAPE'] for s in scores])),scores=scores)
        rows.append(row);print('STATS08',name,row['mean_mape'],flush=True)
    write(OUT/'statistics/summary.json',dict(rows=rows))

class MAPEModel(core.Model):
    def forward(self,b):
        location=backbone_forward(self,b)['point']
        # Strict positivity avoids a dead gradient at zero from clamp/expm1.
        return dict(log_prediction=location.clamp(-12,23),prediction=location.clamp(-12,23).exp())

def config(arm,seed):
    return core.Config(cells=CELLS,name=arm,width=64,head='point',transform='log',
        peers=True,prior=.5,dropout=.2,lr=3e-4,windows=4,seed=seed)

def objective(out,b,arm):
    y=b['y'];w=b['weight']*(y>0);safe=y.clamp_min(1)
    if arm=='mape_direct':return ((out['prediction']-y).abs()/safe*w).sum()/w.sum().clamp_min(1)
    inverse=w/safe
    return ((out['log_prediction']-safe.log()).abs()*inverse).sum()/inverse.sum().clamp_min(1e-8)

def infer(m,bank):
    m.eval()
    with torch.no_grad():p=m(bank.batch(predict=True))['prediction'].squeeze(0).T.double().cpu().numpy()
    assert p.shape==(289,CELLS) and np.isfinite(p).all() and (p>=0).all()
    return p

def checks():
    core.runtime(42);torch.use_deterministic_algorithms(True);d=Data();cfg=config('mape_direct',42)
    bank=core.Bank(d,720,cfg,'cuda');m=MAPEModel(cfg).cuda();other=Data();other.values[720:]=1e12
    changed=core.Bank(other,720,cfg,'cuda');np.testing.assert_array_equal(infer(m,bank),infer(m,changed))
    np.testing.assert_array_equal(statistical(d,720,12,8),statistical(other,720,12,8))
    np.testing.assert_array_equal(statistical(d,720,12,8)[0],statistical(d,720,12,8)[288])
    b=bank.batch(torch.tensor([len(bank.origins)-2],device='cuda'));altered={k:v.clone() if torch.is_tensor(v) else v for k,v in b.items()}
    altered['y'].masked_fill_(~b['mask'].expand_as(altered['y']),1e6)
    for arm in ['mape_direct','weighted_log']:
        torch.testing.assert_close(objective(m(b),b,arm),objective(m(altered),altered,arm),rtol=0,atol=0)
    assert metrics(d.values[720:1009],np.zeros((289,CELLS)))['MAPE']==100.
    # Exact objective versus the official pooled definition on a complete window.
    b=bank.batch(torch.tensor([0],device='cuda'));b['weight']=torch.ones_like(b['weight']);out=m(b)
    y=b['y'].squeeze(0).T.cpu().numpy();p=out['prediction'].squeeze(0).T.detach().cpu().numpy()
    np.testing.assert_allclose(float(objective(out,b,'mape_direct').detach())*100,metrics(y,p)['MAPE'],rtol=1e-6)
    # Brute-force verification of the weighted-median MAPE point decision.
    values=np.array([[1.,3.],[2.,7.],[20.,40.]])
    median=weighted_median(values,1/values)
    for j in range(2):assert np.mean(abs(median[j]-values[:,j])/values[:,j])<=min(np.mean(abs(v-values[:,j])/values[:,j]) for v in values[:,j])+1e-12
    m.train();opt=torch.optim.AdamW(m.parameters(),lr=.001);start=float(objective(m(b),b,'mape_direct').detach())
    for _ in range(60):
        opt.zero_grad();loss=objective(m(b),b,'mape_direct');assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    m.eval();end=float(objective(m(b),b,'mape_direct').detach());assert end<start*.95
    write(OUT/'checks.json',dict(prefix_invariance=True,invisible_label_invariance=True,lag289=True,zero_mape=100.,official_loss_agreement=True,weighted_median_optimum=True,overfit=[start,end]))
    print('CHECKS08_OK',start,end,flush=True)

def train(arm,o,seed,max_steps=1500):
    steps=[s for s in STEPS if s<=max_steps];assert max_steps in steps
    cfg=config(arm,seed);path=OUT/'lstm'/arm/f's{seed}'/str(o);path.mkdir(parents=True,exist_ok=True)
    identity=dict(source=sha(__file__),backbone=sha(ROOT/'round07_state_lstm.py'),config=dataclasses.asdict(cfg),origin=o,steps=steps,data=Data().fingerprint)
    if (path/'complete.json').exists():assert read(path/'complete.json')['identity']==identity;return
    core.runtime(seed);torch.use_deterministic_algorithms(True);bank=core.Bank(Data(),o,cfg,'cuda');m=MAPEModel(cfg).cuda()
    optimizer=torch.optim.AdamW(m.parameters(),lr=cfg.lr,weight_decay=.03);average=None;history=[];tick=time.perf_counter()
    for step in range(1,max_steps+1):
        m.train();b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
        optimizer.zero_grad(set_to_none=True);loss=objective(m(b),b,arm);assert torch.isfinite(loss);loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        if step>=50:
            if average is None:average=copy.deepcopy(m.state_dict())
            else:
                with torch.no_grad():
                    for key,value in m.state_dict().items():average[key].lerp_(value,.02)
        if step in steps:
            current=copy.deepcopy(m.state_dict());m.load_state_dict(average);p=infer(m,bank);np.save(path/f'prediction{step}.npy',p)
            torch.save(dict(state_dict=m.state_dict(),config=dataclasses.asdict(cfg),origin=o,step=step),path/f'step{step}.pt')
            m.load_state_dict(torch.load(path/f'step{step}.pt',weights_only=True)['state_dict']);np.testing.assert_array_equal(p,infer(m,bank));m.load_state_dict(current)
            row=dict(step=step,seconds=time.perf_counter()-tick,train_loss=float(loss.detach()),scores=evaluate(Data(),o,p) if o+289<=1728 else None)
            history.append(row);write(path/'curve.json',history);print('LSTM08',arm,seed,o,step,row['seconds'],row['scores']['MAPE'] if row['scores'] else None,flush=True)
    write(path/'complete.json',dict(identity=identity,history=history,reload_exact=True));del bank,m,optimizer,average;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--statistics',action='store_true');p.add_argument('--arm',choices=['mape_direct','weighted_log'],default='mape_direct');p.add_argument('--seed',type=int,default=42);p.add_argument('--origins',default=','.join(map(str,ORIGINS)));p.add_argument('--steps',type=int,default=1500);args=p.parse_args()
    if args.check:checks()
    elif args.statistics:stats_run()
    else:
        for o in map(int,args.origins.split(',')):train(args.arm,o,args.seed,args.steps)
