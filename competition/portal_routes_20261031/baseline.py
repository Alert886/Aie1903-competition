import argparse,dataclasses,gc,time,platform
import torch
from common import *
from scratch_core import Config,Bank,Model,loss,infer,runtime

def configs():
    b=Config(cells=CELLS,name='normal_peer',head='normal',peers=True,prior=.5)
    return [b,dataclasses.replace(b,name='normal_short',lookback=144),dataclasses.replace(b,name='normal_small',width=64),
            dataclasses.replace(b,name='point_peer',head='point'),dataclasses.replace(b,name='mq_peer',head='mq'),
            dataclasses.replace(b,name='normal_independent',peers=False),dataclasses.replace(b,name='point_direct',head='point',prior=0.),
            dataclasses.replace(b,name='single_scale',multiscale=False),dataclasses.replace(b,name='mask_augment',augment=.1),
            dataclasses.replace(b,name='short_anchor',short_anchor=1.),dataclasses.replace(b,name='no_season_anchor',prior=0.),
            dataclasses.replace(b,name='metric_low',metric_weight=.25),dataclasses.replace(b,name='metric_high',metric_weight=7.5)]

def verify():
    runtime();d=Data();cfg=configs()[0];cfg.width=64
    b=Bank(d,720,cfg,'cuda');changed=Data();changed.values[720:]=1e9;other=Bank(changed,720,cfg,'cuda')
    for k in ['z','raw','base','mu','sd','globalstats']:assert torch.equal(getattr(b,k),getattr(other,k)),k
    m=Model(cfg).cuda();np.testing.assert_array_equal(infer(m,b),infer(m,other))
    batch=b.batch(torch.tensor([0],device='cuda'));m.eval();first=float(loss(m(batch),batch,cfg,b.scales).detach())
    opt=torch.optim.AdamW(m.parameters(),lr=.002);m.train()
    for _ in range(100):
        opt.zero_grad();v=loss(m(batch),batch,cfg,b.scales);assert torch.isfinite(v);v.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    m.eval();last=float(loss(m(batch),batch,cfg,b.scales).detach());assert last<first*.95,(first,last)
    np.testing.assert_array_equal(seasonal(d.values,720)[0],seasonal(d.values,720)[288])
    y=np.array([0.,10.,1e4,1e5,1e6]);p=np.array([100.,20.,9000.,90000.,900000.]);s=metrics(y,p)
    assert abs(s['MAPE']-32.5)<1e-12 and s['MAPE_n']==4
    write(RUN/'baseline_checks.json',dict(zero_mask_metric=True,prefix_invariance=True,lag289=True,overfit=[first,last],
         track=TRACK,thresholds=THRESHOLDS,data=d.fingerprint,torch=str(torch.__version__),gpu=torch.cuda.get_device_name()))
    print('CHECKS_PASSED',TRACK,first,last,flush=True)

def train(cfg,origin,steps=(100,250,500)):
    out=RUN/f'scratch/{cfg.name}/s{cfg.seed}/{origin}';out.mkdir(parents=True,exist_ok=True)
    identity={'config':dataclasses.asdict(cfg),'origin':origin,'steps':list(steps),'data':Data().fingerprint,
              'core_sha':sha(ROOT/'scratch_core.py')}
    if (out/'complete.json').exists():assert read(out/'complete.json')['identity']==identity;return
    runtime(cfg.seed);bank=Bank(Data(),origin,cfg,'cuda');model=Model(cfg).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
    hist=[];losses=[];start=time.perf_counter()
    for step in range(1,max(steps)+1):
        model.train();batch=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
        opt.zero_grad(set_to_none=True);v=loss(model(batch),batch,cfg,bank.scales);assert torch.isfinite(v);v.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();losses.append(float(v.detach()))
        if step in steps:
            p=infer(model,bank);assert np.isfinite(p).all() and (p>=0).all();np.save(out/f'prediction{step}.npy',p)
            torch.save(dict(state_dict=model.state_dict(),config=dataclasses.asdict(cfg),origin=origin,step=step),out/f'step{step}.pt')
            hist.append(dict(step=step,loss=float(np.mean(losses[-100:])),seconds=time.perf_counter()-start))
            print(TRACK,cfg.name,cfg.seed,origin,hist[-1],flush=True)
    restored=Model(cfg).cuda();restored.load_state_dict(torch.load(out/f'step{max(steps)}.pt',weights_only=True)['state_dict'])
    np.testing.assert_array_equal(p,infer(restored,bank));write(out/'complete.json',dict(identity=identity,history=hist,reload_exact=True))
    del model,bank,opt,restored;gc.collect();torch.cuda.empty_cache()

def screen():
    assert (RUN/'baseline_checks.json').exists()
    for c in configs():
        for o in DEV:train(c,o)
    d=Data();refs=[evaluate(d,o,seasonal(d.values,o)) for o in DEV];rows=[]
    for c in configs():
        for step in [100,250,500]:
            p=[np.load(RUN/f'scratch/{c.name}/s42/{o}/prediction{step}.npy') for o in DEV]
            rows.append(dict(route=c.name,step=step,**compare([evaluate(d,o,a) for o,a in zip(DEV,p)],refs)))
    rows.sort(key=lambda x:-x['gain_percent']);write(RUN/'baseline_screen.json',rows)
    print('BASELINE_SCREEN_COMPLETE',TRACK,rows[:3],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['verify','screen']);a=p.parse_args()
    (verify if a.mode=='verify' else screen)()
