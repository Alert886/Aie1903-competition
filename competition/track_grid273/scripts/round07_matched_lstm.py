"""Matched ablation using the winning Grid273 configuration and optimizer.

Control/aux share initialization, data draws, model size and EMA. Only the
auxiliary classification loss differs. No foundation predictions are loaded.
"""
import argparse,copy,dataclasses,gc,time
import torch
from torch.nn import functional as F
import numpy as np
import scratch_core as core
import generalization_round as previous
from round07_state_lstm import StateModel,StateBank,metric_parts,infer,ORIGINS
from common import *

OUT=RUN/'round07_matched_20261102'
STEPS=[250,500,1000]

def train(arm,o,seed):
    assert TRACK=='grid273'
    cfg=previous.config('regularized_ema',seed)
    folder=OUT/arm/f's{seed}'/str(o);folder.mkdir(parents=True,exist_ok=True)
    identity=dict(source=sha(__file__),state_source=sha(ROOT/'round07_state_lstm.py'),config=dataclasses.asdict(cfg),origin=o,arm=arm,steps=STEPS,data=Data().fingerprint)
    if (folder/'complete.json').exists():assert read(folder/'complete.json')['identity']==identity;return
    core.runtime(seed);torch.use_deterministic_algorithms(True)
    bank=StateBank(Data(),o,cfg,'cuda');m=StateModel(cfg,'state_aux').cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=cfg.lr,weight_decay=.05);average=None;hist=[];tick=time.perf_counter()
    for step in range(1,1001):
        m.train();b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
        out=m(b);v=metric_parts(out['prediction'],b,bank.scales).mean()
        if arm=='aux':
            y=b['y'];target=(y>0).long()+(y>=THRESHOLDS[0]).long()+(y>=THRESHOLDS[1]).long()
            ce=F.cross_entropy(out['logits'].reshape(-1,4),target.reshape(-1),reduction='none').reshape_as(y)
            v=v+.05*(ce*b['weight']).sum()/(b['weight'].sum()*CELLS)
        opt.zero_grad(set_to_none=True);assert torch.isfinite(v);v.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step>=50:
            if average is None:average=copy.deepcopy(m.state_dict())
            else:
                with torch.no_grad():
                    for k,t in m.state_dict().items():average[k].lerp_(t,.02)
        if step in STEPS:
            state=copy.deepcopy(m.state_dict());m.load_state_dict(average)
            p,prob=infer(m,bank);np.save(folder/f'prediction{step}.npy',p);np.save(folder/f'prob{step}.npy',prob)
            torch.save(dict(state_dict=m.state_dict(),config=dataclasses.asdict(cfg),origin=o,step=step),folder/f'step{step}.pt')
            m.load_state_dict(torch.load(folder/f'step{step}.pt',weights_only=True)['state_dict']);np.testing.assert_array_equal(p,infer(m,bank)[0]);m.load_state_dict(state)
            row=dict(step=step,seconds=time.perf_counter()-tick,loss=float(v.detach()),scores=evaluate(Data(),o,p) if o+289<=1728 else None)
            hist.append(row);write(folder/'curve.json',hist);print('MATCHED',arm,seed,o,step,row['seconds'],flush=True)
    write(folder/'complete.json',dict(identity=identity,history=hist,reload_exact=True))
    del m,bank,opt,average;gc.collect();torch.cuda.empty_cache()

def report(seed):
    d=Data();rows=[];ref=ROOT.parent/'reference'/TRACK
    for arm in ['control','aux']:
        for step in STEPS:
            ps={o:np.load(OUT/arm/f's{seed}'/str(o)/f'prediction{step}.npy') for o in ORIGINS}
            control=[evaluate(d,o,np.load(OUT/'control'/f's{seed}'/str(o)/f'prediction{step}.npy')) for o in ORIGINS]
            paired=compare([evaluate(d,o,ps[o]) for o in ORIGINS],control)
            for amount in [1.,.1,.25]:
                predictions={o:(1-amount)*np.load(ref/'fusion'/f'prediction_{o}.npy')+amount*ps[o] for o in ORIGINS}
                c=compare([evaluate(d,o,predictions[o]) for o in ORIGINS],[evaluate(d,o,np.load(ref/'fusion'/f'prediction_{o}.npy')) for o in ORIGINS])
                pure_comparison=compare([evaluate(d,o,ps[o]) for o in ORIGINS],[evaluate(d,o,np.load(ref/'pure'/f'prediction_{o}.npy')) for o in ORIGINS])
                rows.append(dict(arm=arm,step=step,amount=amount,comparison=c,qualifies=qualifies(c,6),paired_control=paired,vs_best_pure=pure_comparison))
    write(OUT/f'result_s{seed}.json',dict(rows=rows,exposed_history=True))
    for r in sorted(rows,key=lambda r:r['comparison']['gain_percent'],reverse=True):print('MATCHED_RESULT',r,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--arm',choices=['control','aux']);p.add_argument('--origins',default=','.join(map(str,ORIGINS)));p.add_argument('--report',action='store_true');args=p.parse_args()
    if args.report:report(args.seed)
    else:
        for o in map(int,args.origins.split(',')):train(args.arm,o,args.seed)
