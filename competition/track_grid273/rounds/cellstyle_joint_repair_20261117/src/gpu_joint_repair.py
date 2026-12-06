"""Causal, GPU-trained Grid273 repair: matched pointwise and joint models.

Uses a frozen inherited forecast bank, not independent foundation-model retraining.
Never reads labels at/after each forecast origin when constructing features or fits.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'
import sys, json, time, hashlib, argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0, '/root/grid273_round_20261115')
import run_experiments as src
from stage3_compact_gates import build_pseudo_balanced

ROOT = Path(__file__).resolve().parent
ORIGINS = [336, 625, 861, 1150, 1439, 1728]
METHODS = ['pointwise_equal', 'temporal_equal', 'cell_temporal_equal', 'cell_temporal_minimax']
SEEDS = [1903, 2026]
EPOCHS = 192

def write_json(name, obj):
    (ROOT / name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

def prepare():
    y, cells, ta, nat, natp, g12, g4, heads, emp, pack = src.load_all_inputs()
    latest = dict(np.load(ROOT / 'parent_latest.npz'))
    refs = {o: (latest[f'prediction_{o}'] if o >= 861 else build_pseudo_balanced(o, pack, nat, g12, g4)) for o in ORIGINS}
    features, audit = {}, {}
    for o in ORIGINS:
        prefix = y[:o-290].copy()
        f = src.build_multifamily_features(o, prefix, cells, pack, nat, g12, g4, heads, emp)
        b, p = pack[f'r70_{o}'], refs[o]
        A = np.maximum(p, 2000.)
        extra = [np.log1p(p)/15., np.clip((p-b)/A,-2,2)]
        for v in [nat[f'mean_{o}'], nat[f'q25_{o}'], nat[f'q50_{o}'], nat[f'q75_{o}'], nat[f'q90_{o}']]:
            extra.append(np.clip((v-p)/A,-5,20))
        features[o] = np.concatenate([f, np.stack(extra,-1)],-1).astype(np.float32)
        poisoned = y.copy()
        poisoned[o-290:] = 9.87654321e11
        check = src.build_multifamily_features(o, poisoned[:o-290], cells, pack, nat, g12, g4, heads, emp)
        assert np.array_equal(f, check)
        audit[str(o)] = {'feature_future_mutation_max_abs_diff':float(np.max(np.abs(f-check))), 'prefix_last_index':o-1}
    write_json('CAUSAL_AUDIT.json', {'origins':audit,'caveat':'Inherited forecast bank and historical dates previously explored; mutation test covers new feature pipeline only.'})
    np.savez_compressed(ROOT/'feature_bank.npz', **{f'x_{o}':features[o] for o in ORIGINS}, **{f'p_{o}':refs[o] for o in ORIGINS}, y=y, cells=cells)
    return features, refs, y, cells

class JointRepair(nn.Module):
    def __init__(self, dim, cells, temporal=False, joint=False):
        super().__init__()
        self.temporal, self.joint = temporal, joint
        self.enc = nn.Sequential(nn.Linear(dim,48), nn.SiLU(), nn.Linear(48,32), nn.SiLU())
        if temporal:
            self.t1 = nn.Conv1d(32,32,7,padding=3,groups=32)
            self.t2 = nn.Conv1d(32,32,7,padding=12,dilation=4,groups=32)
            self.tm = nn.Linear(32,32)
        if joint:
            self.cm = nn.Linear(32,32)
            self.register_buffer('cells', torch.tensor(cells,dtype=torch.long))
            self.register_buffer('counts',torch.tensor(np.bincount(cells,minlength=30),dtype=torch.float32).clamp_min(1))
            # Fixed matrix pooling avoids nondeterministic CUDA atomic index_add.
            pool=np.eye(30,dtype=np.float32)[cells]/np.maximum(np.bincount(cells,minlength=30),1)[None,:]
            self.register_buffer('pool',torch.tensor(pool,dtype=torch.float32))
        self.head = nn.Linear(32,1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self,x):
        h = self.enc(x)
        if self.temporal:
            b,t,g,c = h.shape
            z = h.permute(0,2,3,1).reshape(b*g,c,t)
            z = self.t2(torch.nn.functional.silu(self.t1(z)))
            z = z.reshape(b,g,c,t).permute(0,3,1,2)
            h = h + .25*self.tm(z)
        if self.joint:
            pooled = (h.transpose(2,3) @ self.pool.to(h.dtype)).transpose(2,3)
            h = h + .25*self.cm(pooled[:,:,self.cells,:])
        return .20*torch.tanh(self.head(torch.nn.functional.silu(h)).squeeze(-1)).float()

def risk(p,y,mask,smooth=None):
    # A vector of five exact competition risks, except an optional differentiable
    # smooth absolute value during optimization. RMSE is not replaced by clipped MSE.
    err = p-y
    ae = torch.abs(err) if smooth is None else torch.sqrt(err*err+smooth*smooth)
    vals = [(ae*mask).sum()/mask.sum(), torch.sqrt((err.square()*mask).sum()/mask.sum()+1e-12)]
    for threshold in [0,1e4,1e5]:
        m = mask * ((y>0) if threshold==0 else (y>=threshold))
        vals.append(100.*(ae/y.clamp_min(1.)*m).sum()/m.sum().clamp_min(1.))
    return torch.stack(vals)

def flow_gate(p,method):
    if method.endswith('microflow'): return torch.exp(-(p/2000.).square())
    if method.endswith('tinyflow'): return torch.exp(-(p/500.).square())
    if method.endswith('lowflow'): return torch.exp(-(p/1e4).square())
    if method.endswith('midflow'): return (1-torch.exp(-(p/1e4).square()))*torch.exp(-(p/3e5).square())
    if method.endswith('highflow'): return 1-torch.exp(-(p/3e5).square())
    return torch.ones_like(p)

def train_origin(o, method, seeds=SEEDS):
    bank = dict(np.load(ROOT/'feature_bank.npz'))
    y,cells=bank['y'],bank['cells']
    ix,chosen=src.resolved_rows(o,ORIGINS)
    prev = sorted(set(s for s,h in chosen))
    masks = np.zeros((len(prev),289,273),np.float32)
    yy = np.zeros_like(masks)
    ids = {s:i for i,s in enumerate(prev)}
    for t,(s,h) in zip(ix,chosen):
        masks[ids[s],h,:]=1
        yy[ids[s],h,:]=y[t-290]
    assert max(ix)<o and len(ix)==len(set(ix)) and min(ix)>=336
    X = np.stack([bank[f'x_{s}'] for s in prev])
    P = np.stack([bank[f'p_{s}'] for s in prev]).astype(np.float32)
    Xte=bank[f'x_{o}'][None]
    use=masks.astype(bool)
    mu=X[use].mean(0); sd=np.maximum(X[use].std(0),.05)
    xt=torch.tensor(np.clip((X-mu)/sd,-8,8),device='cuda')
    xv=torch.tensor(np.clip((Xte-mu)/sd,-8,8),device='cuda')
    pt=torch.tensor(P,device='cuda'); yt=torch.tensor(yy,device='cuda'); mt=torch.tensor(masks,device='cuda')
    At=pt.clamp_min(2000.)
    gate=flow_gate(pt,method)
    weights=[.2]*5
    if method.endswith(('balanced','safemax')): weights=[.3,.3,.1,.15,.15]
    if method.endswith('rmse'): weights=[.2,.5,.1,.1,.1]
    if method.endswith('highflow'): weights=[.3,.4,0.,.1,.2]
    weights=torch.tensor(weights,device='cuda')
    # Normalization is fitted only on already observed, deduplicated target rows.
    with torch.no_grad():
        ref=risk(pt,yt,mt)
    # Actual calendar days, rather than overlapping forecast windows, get equal weight.
    dayids=sorted(set(int(t//288) for t in ix))
    daymasks=[]
    for d in dayids:
        dm=np.zeros_like(masks)
        for t,(s,h) in zip(ix,chosen):
            if t//288==d: dm[ids[s],h,:]=1
        if dm.sum() >= 36*273: daymasks.append(torch.tensor(dm,device='cuda'))
    dayref=[risk(pt,yt,m).detach() for m in daymasks]
    out=[]; paths=[]
    modeldir=ROOT/'models';modeldir.mkdir(exist_ok=True)
    for seed in seeds:
        t0=time.time();torch.manual_seed(seed)
        model=JointRepair(X.shape[-1],cells,'temporal' in method,'cell_' in method).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=1.5e-3,weight_decay=.03)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=8e-5)
        model.train()
        for ep in range(EPOCHS):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): z=model(xt)
            z=z*gate
            pred=(pt+At*z).clamp_min(0.)
            rr=risk(pred,yt,mt,smooth=.002*At)/ref-1.
            loss=(rr*weights).sum()+.15*(z.square()*mt).sum()/mt.sum()
            if method.endswith('minimax'):
                dr=torch.stack([risk(pred,yt,m,smooth=.002*At)/r-1. for m,r in zip(daymasks,dayref)])
                loss=loss + .025*torch.logsumexp(dr.reshape(-1)/.025,dim=0)
            if method.endswith('safemax'):
                dr=torch.stack([risk(pred,yt,m,smooth=.002*At)/r-1. for m,r in zip(daymasks,dayref)])
                loss=loss + 2.*torch.relu(dr).mean()
            if not torch.isfinite(loss): raise RuntimeError(f'nonfinite loss {o} {method} {seed} {ep}')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();sched.step()
            if (ep+1)%64==0:
                print(json.dumps({'origin':o,'method':method,'seed':seed,'epoch':ep+1,'loss':float(loss.detach()),'elapsed_seconds':round(time.time()-t0,1)}),flush=True)
        model.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): z=model(xv).cpu().numpy()[0]
        fname=modeldir/f'{o}_{method}_{seed}.pt'
        torch.save({'state_dict':model.state_dict(),'mu':mu,'sd':sd,'cells':cells,'origin':o,'method':method,'train_first':min(ix),'train_last':max(ix),'train_unique_timestamps':len(ix),'epochs':EPOCHS,'seed':seed},fname)
        clone=JointRepair(X.shape[-1],cells,'temporal' in method,'cell_' in method).cuda()
        clone.load_state_dict(torch.load(fname,weights_only=False,map_location='cuda')['state_dict']);clone.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): zz=clone(xv).cpu().numpy()[0]
        assert np.array_equal(z,zz),'Checkpoint replay mismatch'
        with torch.no_grad(): zg=z*flow_gate(torch.tensor(bank[f'p_{o}'],dtype=torch.float32,device='cuda'),method).cpu().numpy()
        out.append(zg);paths.append(str(fname)); del clone,model
    parent=bank[f'p_{o}'].astype(np.float64)
    result={'delta':np.mean(out,axis=0).astype(np.float64)*np.maximum(parent,2000.),'parent':parent}
    np.savez_compressed(ROOT/f'pred_{o}_{method}.npz',**result)
    write_json(f'audit_{o}_{method}.json',{'origin':o,'method':method,'cuda_device':torch.cuda.get_device_name(),'torch':torch.__version__,'seeds':seeds,'checkpoints':paths,'replay_bitwise_equal':True,'training_first':min(ix),'training_last':max(ix),'unique_training_timestamps':len(ix),'forecast_timestamps':[o,o+288],'future_labels_used':False,'training_seconds':round(time.time()-t0,2)})
    print('DONE',o,method,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--origins',nargs='+',type=int,default=[861,1150]);ap.add_argument('--methods',nargs='+',default=METHODS);args=ap.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    if args.prepare: prepare()
    for o in args.origins:
        for method in args.methods:
            if not (ROOT/f'pred_{o}_{method}.npz').exists(): train_origin(o,method)
    write_json('RUN_COMPLETED.json',{'origins':args.origins,'methods':args.methods,'cuda_device':torch.cuda.get_device_name(),'finished_at_unix':time.time()})

if __name__=='__main__': main()
