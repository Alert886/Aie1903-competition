"""Train multi-step Grid curves from raw, arrived weekday data on CUDA.

No pretrained prediction is a network input. Inherited predictions are used only
after training, as a comparison and as an optional protected mixture anchor.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='4'
import json,time,argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.ndimage import uniform_filter1d
ROOT=Path(__file__).resolve().parent
METHODS=['raw_five','raw_balanced','raw_loghuber','raw_mean']
SEEDS=[1903,2026]
STEPS=480

def build_features(prefix,cells):
    n=len(prefix);assert n>=288
    h=np.arange(289);a=prefix[-288:][h%288]
    prev=prefix[-576:-288][h%288] if n>=576 else a
    scale=np.maximum(prefix[-288:].mean(0),2000.)
    logs=lambda v:np.arcsinh(v/20000.)
    B=lambda v:np.broadcast_to(v[None],a.shape)
    recent=[prefix[-k:].mean(0) for k in [12,72,288]]
    cm=np.stack([a[:,cells==c].sum(1) for c in range(30)],1)[:,cells]
    phase=2*np.pi*((n+h)%288)/288
    x=[logs(a),logs(prev),np.clip(np.log((a+100.)/(prev+100.)),-4,4),
       logs(uniform_filter1d(a,size=12,axis=0,mode='wrap')),logs(uniform_filter1d(a,size=48,axis=0,mode='wrap')),
       *[B(logs(v)) for v in recent],B(logs(prefix[-1])),B(np.log(scale)),
       np.log((a+100)/(cm+1000)),B(np.log((recent[0]+1000)/(recent[2]+1000))),
       np.broadcast_to(np.sin(phase)[:,None],a.shape),np.broadcast_to(np.cos(phase)[:,None],a.shape),
       np.broadcast_to(np.sin(2*phase)[:,None],a.shape),np.broadcast_to(np.cos(2*phase)[:,None],a.shape),
       np.broadcast_to((h/288.)[:,None],a.shape)]
    return np.stack(x,-1).astype(np.float32),a.astype(np.float32),np.broadcast_to(scale[None],a.shape).astype(np.float32)

class CurveNet(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(dim,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.c1=nn.Conv1d(32,32,9,padding=4,groups=32)
        self.c2=nn.Conv1d(32,32,9,padding=16,dilation=4,groups=32)
        self.mix=nn.Linear(32,32)
        self.out=nn.Linear(32,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x,a,s):
        z=self.enc(x);b,t,g,c=z.shape
        q=z.permute(0,2,3,1).reshape(b*g,c,t)
        q=self.c2(torch.nn.functional.silu(self.c1(q)))
        q=q.reshape(b,g,c,t).permute(0,3,1,2)
        z=z+.25*self.mix(q)
        delta=2.*torch.tanh(self.out(torch.nn.functional.silu(z)).squeeze(-1)).float()
        return (a+s*delta).clamp_min(0.)

def risks(p,y,w,smooth=None):
    e=p-y;ae=torch.abs(e) if smooth is None else torch.sqrt(e.square()+smooth.square())
    out=[(ae*w).sum()/w.sum(),torch.sqrt((e.square()*w).sum()/w.sum()+1e-12)]
    for threshold in [0,1e4,1e5]:
        m=w*((y>0) if threshold==0 else (y>=threshold))
        out.append(100*(ae/y.clamp_min(1.)*m).sum()/m.sum().clamp_min(1.))
    return torch.stack(out)

def train(o,method):
    started=time.time();bank=np.load(ROOT/'feature_bank.npz');cells=bank['cells'];prefix=bank['y'][:o-290].copy()
    cutoffs=list(range(288,len(prefix)-47,24))
    counts=np.zeros(len(prefix))
    for c in cutoffs: counts[c:min(c+289,len(prefix))]+=1
    xs=[];aa=[];ss=[];yy=[];ww=[]
    for c in cutoffs:
        x,a,s=build_features(prefix[:c],cells)
        n=min(289,len(prefix)-c)
        target=np.zeros((289,273),np.float32);target[:n]=prefix[c:c+n]
        weight=np.zeros((289,273),np.float32);weight[:n]=1/counts[c:c+n,None]
        xs.append(x);aa.append(a);ss.append(s);yy.append(target);ww.append(weight)
    X,A,S,Y,W=map(np.stack,[xs,aa,ss,yy,ww])
    # Preprocessing is a function of raw context only, including its scales.
    mu=X.mean((0,1,2));sd=np.maximum(X.std((0,1,2)),.05)
    x,a,s=build_features(prefix,cells)
    poisoned=bank['y'].copy();poisoned[o-290:]=9.87654321e11
    x2,a2,s2=build_features(poisoned[:o-290],cells)
    assert np.array_equal(x,x2) and np.array_equal(a,a2) and np.array_equal(s,s2)
    xt=torch.tensor(np.clip((X-mu)/sd,-8,8),device='cuda');at=torch.tensor(A,device='cuda');st=torch.tensor(S,device='cuda');yt=torch.tensor(Y,device='cuda');wt=torch.tensor(W,device='cuda')
    xv=torch.tensor(np.clip((x[None]-mu)/sd,-8,8),device='cuda');av=torch.tensor(a[None],device='cuda');sv=torch.tensor(s[None],device='cuda')
    with torch.no_grad():ref=risks(at,yt,wt)
    weights=torch.tensor([.3,.3,.1,.15,.15] if method=='raw_balanced' else [.2]*5,device='cuda')
    preds=[];checkpoint_paths=[]
    (ROOT/'raw_models').mkdir(exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=CurveNet(X.shape[-1]).cuda();opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=.03)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=1e-4)
        for step in range(STEPS):
            idx=torch.randperm(len(cutoffs),device='cuda')[:min(4,len(cutoffs))]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):p=model(xt[idx],at[idx],st[idx])
            if method=='raw_loghuber':
                e=torch.asinh(p/20000.)-torch.asinh(yt[idx]/20000.)
                loss=(torch.nn.functional.smooth_l1_loss(e,torch.zeros_like(e),reduction='none',beta=.2)*wt[idx]).sum()/wt[idx].sum()
            elif method=='raw_mean':
                loss=(((p-yt[idx])/ref[1]).square()*wt[idx]).sum()/wt[idx].sum()
            else:
                loss=(risks(p,yt[idx],wt[idx],smooth=.002*st[idx])/ref*weights).sum()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();sched.step()
            if (step+1)%160==0:print(json.dumps({'origin':o,'method':method,'seed':seed,'step':step+1,'loss':float(loss.detach()),'elapsed_seconds':round(time.time()-started,2)}),flush=True)
        model.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):p=model(xv,av,sv).cpu().numpy()[0]
        path=ROOT/'raw_models'/f'{o}_{method}_{seed}.pt'
        torch.save({'state_dict':model.state_dict(),'mu':mu,'sd':sd,'seed':seed,'method':method,'origin':o,'steps':STEPS},path)
        clone=CurveNet(X.shape[-1]).cuda();clone.load_state_dict(torch.load(path,weights_only=False,map_location='cuda')['state_dict']);clone.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):p2=clone(xv,av,sv).cpu().numpy()[0]
        assert np.array_equal(p,p2)
        preds.append(p);checkpoint_paths.append(str(path));del clone,model
    np.savez_compressed(ROOT/f'pred_{o}_{method}.npz',raw=np.mean(preds,axis=0).astype(np.float64),parent=bank[f'p_{o}'])
    audit={'origin':o,'method':method,'cuda_device':torch.cuda.get_device_name(),'torch':torch.__version__,'new_model_inputs':'raw arrived weekday flow and Cell membership only; no forecast cache input','train_context':288,'forecast_horizon':289,'rolling_training_cutoffs_full_index':[c+290 for c in cutoffs],'latest_target_full_index':o-1,'partially_observed_horizons_masked':True,'training_target_overlap':'inverse-multiplicity weighted, each observed timestamp has total weight 1','future_input_mutation_unchanged':True,'checkpoint_replay_bitwise_equal':True,'seeds':SEEDS,'steps_per_seed':STEPS,'checkpoint_paths':checkpoint_paths,'training_seconds':round(time.time()-started,2),'peak_allocated_gpu_mib':round(torch.cuda.max_memory_allocated()/2**20,2)}
    (ROOT/f'audit_{o}_{method}.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('DONE',o,method,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--origins',nargs='+',type=int,default=[861,1150]);ap.add_argument('--methods',nargs='+',default=METHODS);args=ap.parse_args();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    for o in args.origins:
        for m in args.methods:
            if not (ROOT/f'pred_{o}_{m}.npz').exists():train(o,m)
