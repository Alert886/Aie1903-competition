"""Matched early-window LSTM ablation with a known future weekend covariate.

Early origins recover some Sunday training targets discarded by start>=288.
No pretrained forecasts or weights enter this training. Saturday remains an
unvalidated calendar regime because public history has no complete Saturday.
"""
import dataclasses
import gc
import time
import numpy as np
import torch
from torch import nn
from common import *
import pure_routes as pure
import scratch_core as core

OUT=RUN/'calendar_lstm_20261101'
ORIGINS=[576,720,864,1008,1152,1439,1728]
STEPS=[250,500]


class Projection(nn.Module):
    def __init__(self,original):
        super().__init__();self.original=original
        self.weekend_weight=nn.Parameter(torch.zeros(original.out_features))
        self.weekend=None
    def forward(self,x):
        assert self.weekend is not None
        return self.original(x)+self.weekend[...,None]*self.weekend_weight


class Model(nn.Module):
    def __init__(self,cfg,calendar):
        super().__init__();self.calendar=calendar
        self.network=(pure.Refine if TRACK=='cell30' else pure.Recurrent)(cfg)
        self.network.future=Projection(self.network.future)
    def forward(self,b):
        n,c,_=b['x'].shape
        w=b['weekend'][:,None,::4].expand(n,c,-1)
        self.network.future.weekend=w if self.calendar else torch.zeros_like(w)
        return self.network(b)


class Bank(pure.FlexibleBank):
    def __init__(self,data,cutoff,cfg):
        super().__init__(data,cutoff,cfg,'cuda')
        self.weekend=torch.tensor(np.asarray(data.timestamps.dayofweek>=5),device='cuda',dtype=torch.float32)
    def batch(self,ids=None,predict=False):
        if predict:ids=torch.tensor([len(self.origins)-1],device=self.device)
        b=super().batch(ids,predict)
        b['weekend']=self.weekend[self.os[ids,None]+self.h]
        return b


def config(arm):
    name='refine_smooth_1.0' if TRACK=='cell30' else 'sqrt_balanced'
    cfg=next(c for c in pure.configurations() if c.name==name)
    return dataclasses.replace(cfg,name=arm,lookback=144,early=True)


def verify():
    core.runtime();cfg=config('early_calendar');d=Data();bank=Bank(d,720,cfg)
    model=Model(cfg,True).cuda()
    changed=Data();changed.values[720:]=1e9;other=Bank(changed,720,cfg)
    np.testing.assert_array_equal(pure.prediction(model,bank,cfg),pure.prediction(model,other,cfg))
    b=bank.batch(torch.tensor([0],device='cuda'))
    assert b['weekend'].any(), 'No weekend target support recovered'
    model.train();v=pure.objective(model(b),b,cfg,bank);v.backward()
    assert torch.isfinite(model.network.future.weekend_weight.grad).all()
    # Last window has many masked labels; their values must have no effect.
    model.eval();b=bank.batch(torch.tensor([len(bank.origins)-2],device='cuda'))
    v=pure.objective(model(b),b,cfg,bank)
    alt={k:x.clone() if torch.is_tensor(x) else x for k,x in b.items()}
    for key in ['target','y']:alt[key].masked_fill_(~b['mask'].expand_as(alt[key]),1e6)
    torch.testing.assert_close(v,pure.objective(model(alt),alt,cfg,bank),rtol=0,atol=0)
    write(OUT/'checks.json',dict(prefix_invariance=True,weekend_targets_available=True,masked_labels_invariant=True))


def train(arm,origin):
    cfg=config(arm);folder=OUT/arm/str(origin);folder.mkdir(parents=True,exist_ok=True)
    identity=dict(config=dataclasses.asdict(cfg),origin=origin,source=sha(__file__),data=Data().fingerprint)
    if (folder/'complete.json').exists():
        assert read(folder/'complete.json')['identity']==identity
        return
    core.runtime(cfg.seed);d=Data();bank=Bank(d,origin,cfg);model=Model(cfg,arm=='early_calendar').cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
    history=[];tick=time.perf_counter()
    for step in range(1,501):
        model.train();b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
        opt.zero_grad(set_to_none=True);v=pure.objective(model(b),b,cfg,bank)
        assert torch.isfinite(v);v.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step not in STEPS:continue
        p=pure.prediction(model,bank,cfg);np.save(folder/f'prediction{step}.npy',p)
        torch.save(dict(state_dict=model.state_dict(),config=dataclasses.asdict(cfg)),folder/f'step{step}.pt')
        history.append(dict(step=step,training_batch_loss=float(v.detach()),seconds=time.perf_counter()-tick,
                  scores=evaluate(d,origin,p) if origin<1728 else None))
        print('CALENDAR_LSTM',TRACK,arm,origin,step,round(history[-1]['seconds'],1),flush=True)
    # Build a genuinely fresh module; all forward-time calendar state is supplied anew.
    restored=Model(cfg,arm=='early_calendar').cuda()
    restored.load_state_dict(torch.load(folder/'step500.pt',weights_only=True)['state_dict'])
    np.testing.assert_array_equal(p,pure.prediction(restored,bank,cfg))
    write(folder/'complete.json',dict(identity=identity,history=history,reload_exact=True))
    del bank,model,restored,opt;gc.collect();torch.cuda.empty_cache()


def summarize():
    d=Data();origins=ORIGINS[:-1]
    control=[evaluate(d,o,np.load(RUN/'generalization_20261101/control/s42'/str(o)/'prediction500.npy')) for o in origins]
    rows=[]
    for arm in ['early_only','early_calendar']:
        for step in STEPS:
            scores=[evaluate(d,o,np.load(OUT/arm/str(o)/f'prediction{step}.npy')) for o in origins]
            early=[evaluate(d,o,np.load(OUT/'early_only'/str(o)/f'prediction{step}.npy')) for o in origins]
            rows.append(dict(arm=arm,step=step,vs_old_pure=compare(scores,control),vs_matched_early=compare(scores,early)))
    write(OUT/'result.json',dict(rows=rows,seed=42,exposed_history=True,
        caveat='Any early-only gain conflates shorter context and more targets. Calendar effect is isolated by matched early_only at the same step. No held-out complete weekend exists.'))
    print('CALENDAR_RESULT',TRACK,rows,flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    registration=dict(source=sha(__file__),origins=ORIGINS,steps=STEPS,seed=42,
                      arms=['early_only','early_calendar'],known_future_calendar=True,pretrained_inputs=False)
    path=OUT/'registration.json'
    if path.exists():assert read(path)==registration
    else:write(path,registration)
    verify()
    for arm in registration['arms']:
        for o in ORIGINS:train(arm,o)
    summarize()
