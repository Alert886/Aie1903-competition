"""Fresh pure LSTM: low-frequency trajectory plus bounded optional detail.

No external predictions or pretrained weights. Prefix-only training and scalers.
The fixed grid is registered before this script is run, not selected on test scores.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ORIGINS=[576,720,864,1008,1152,1439,1728]
STEPS=[200,600]
SEEDS=[42,1903]
SPECS=['coarse','coarse_detail']
H=289;CONTEXT=144

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')

def prior(prefix,s):
    # Including h=288: force the selected seasonal index strictly below s.
    ids=s+np.arange(H)-288
    ids=np.where(ids>=s,ids-288,ids)
    fallback=np.broadcast_to(prefix[:s].mean(0),(H,30)).copy()
    total=np.zeros((H,30));count=np.zeros(H)
    for _ in range(6):
        ok=ids>=0
        total[ok]+=prefix[ids[ok]];count[ok]+=1
        ids=ids-288
    return np.divide(total,count[:,None],out=fallback,where=count[:,None]>0)

class Bank:
    def __init__(self,values,origin,device):
        self.origin=origin;self.prefix=np.ascontiguousarray(values[:origin]).copy()
        self.scale=np.maximum(self.prefix.mean(0),1.)
        assert np.isfinite(self.prefix).all()
        normalized=self.prefix/self.scale
        phase=(np.arange(origin))*2*np.pi/288  # row 0 is 23:50
        transformed=np.arcsinh(normalized)
        full=np.stack([transformed,normalized.clip(0,10),
            np.broadcast_to(transformed.mean(1)[:,None],transformed.shape),
            np.broadcast_to(transformed.std(1)[:,None],transformed.shape),
            np.broadcast_to(np.sin(phase)[:,None],transformed.shape),
            np.broadcast_to(np.cos(phase)[:,None],transformed.shape)],-1).astype('float32')
        self.origins=list(range(CONTEXT,origin-H+1,6))
        assert self.origins and max(self.origins)+H<=origin
        self.x=torch.tensor(np.stack([full[s-CONTEXT:s].transpose(1,0,2) for s in self.origins+[origin]]),device=device)
        self.base=torch.tensor(np.stack([prior(self.prefix,s).T for s in self.origins+[origin]]),dtype=torch.float32,device=device)
        self.y=torch.tensor(np.stack([self.prefix[s:s+H].T for s in self.origins]),dtype=torch.float32,device=device)
        self.sc=torch.tensor(self.scale,dtype=torch.float32,device=device)
        future=np.array([((s+np.arange(H))*2*np.pi/288) for s in self.origins+[origin]])
        self.clock=torch.tensor(np.stack([np.sin(future),np.cos(future),np.broadcast_to(np.arange(H)/288,future.shape)],-1),dtype=torch.float32,device=device)
        err=self.y-self.base[:-1]
        self.loss_scale=(err.abs().mean().clamp_min(1),err.square().mean().sqrt().clamp_min(1))

    def batch(self,ids):
        n=len(ids);x=self.x[ids].reshape(n*30,CONTEXT,6)
        b=self.base[ids].reshape(n*30,H)
        scale=self.sc.repeat(n)
        known=self.clock[ids,None].expand(n,30,H,3).reshape(n*30,H,3)
        return x,b,scale,known

class Model(nn.Module):
    def __init__(self,detail):
        super().__init__();self.detail=detail
        self.encoder=nn.LSTM(6,64,batch_first=True)
        self.coarse=nn.Linear(64,25)
        nn.init.zeros_(self.coarse.weight);nn.init.zeros_(self.coarse.bias)
        self.fine=nn.Sequential(nn.Linear(68,32),nn.Tanh(),nn.Linear(32,1)) if detail else None
        if detail:nn.init.zeros_(self.fine[-1].weight);nn.init.zeros_(self.fine[-1].bias)
        # Fixed interpolation matrix avoids CUDA interpolation-backward nondeterminism.
        knots=np.arange(H)/12;left=np.floor(knots).astype(int).clip(0,24);right=np.minimum(left+1,24)
        matrix=np.zeros((25,H),dtype='float32');frac=knots-left
        matrix[left,np.arange(H)]+=1-frac;matrix[right,np.arange(H)]+=frac
        self.register_buffer('interpolation',torch.tensor(matrix))

    def forward(self,batch):
        x,base,scale,known=batch
        _,(hidden,_)=self.encoder(x);z=hidden[-1]
        residual=.5*torch.tanh(self.coarse(z)@self.interpolation)
        if self.detail:
            f=torch.cat([z[:,None,:].expand(-1,H,-1),known,torch.asinh(base/scale[:,None])[...,None]],-1)
            residual=residual+.1*torch.tanh(self.fine(f)[...,0])
        return torch.clamp_min(base+scale[:,None]*residual,0)

def infer(model,bank):
    model.eval()
    with torch.inference_mode():return model(bank.batch([len(bank.origins)])).T.double().cpu().numpy()

def train(data_path,out):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    table=pd.read_csv(data_path);values=table.iloc[:,1:].to_numpy(dtype=float)
    assert values.shape==(1728,30)
    identity=dict(specs=SPECS,seeds=SEEDS,steps=STEPS,origins=ORIGINS,context=CONTEXT,
        data_sha256=hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        objective='equal raw MAE/RMSE normalized by training seasonal errors; curvature penalty .01',
        label_end_rule='s+289<=origin',uses_pretrained=False,automatic_submission=False)
    protocol=out/'training_protocol.json'
    if protocol.exists():assert json.loads(protocol.read_text())==identity
    else:write(protocol,identity)
    for spec in SPECS:
        for seed in SEEDS:
            for o in ORIGINS:
                folder=out/spec/f's{seed}'/str(o);folder.mkdir(parents=True,exist_ok=True)
                if (folder/'complete.json').exists():continue
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                bank=Bank(values,o,'cuda');model=Model(spec=='coarse_detail').cuda()
                opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
                tick=time.perf_counter();curves=[];scale_mae,scale_rmse=bank.loss_scale
                for step in range(1,max(STEPS)+1):
                    ids=np.random.randint(len(bank.origins),size=4).tolist()
                    model.train();pred=model(bank.batch(ids));truth=bank.y[ids].reshape(-1,H)
                    err=pred-truth
                    dual=.5*(err.abs().mean()/scale_mae+err.square().mean().sqrt()/scale_rmse)
                    second=(pred[:,2:]-2*pred[:,1:-1]+pred[:,:-2])/bank.sc.repeat(4)[:,None]
                    loss=dual+.01*second.square().mean()
                    assert torch.isfinite(loss)
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                    if step%100==0:curves.append(dict(step=step,loss=float(loss.detach()),dual=float(dual.detach())))
                    if step in STEPS:
                        p=infer(model,bank);assert np.isfinite(p).all() and (p>=0).all()
                        np.save(folder/f'prediction{step}.npy',p)
                        checkpoint=dict(state_dict=model.state_dict(),spec=spec,seed=seed,origin=o,step=step,scale=bank.scale.tolist())
                        torch.save(checkpoint,folder/f'step{step}.pt')
                        restored=Model(spec=='coarse_detail').cuda();restored.load_state_dict(torch.load(folder/f'step{step}.pt',weights_only=True)['state_dict'])
                        np.testing.assert_array_equal(infer(restored,bank),p);del restored
                if o==1008:
                    changed=values.copy();changed[o:]=1e12;other=Bank(changed,o,'cuda')
                    np.testing.assert_array_equal(infer(model,other),infer(model,bank));del other
                write(folder/'complete.json',dict(identity=identity,spec=spec,seed=seed,origin=o,
                    last_training_label=max(bank.origins)+H-1,training_windows=len(bank.origins),
                    seconds=time.perf_counter()-tick,curves=curves,checkpoint_reload_equal=True,
                    future_mutation_checked=o==1008,parameters=sum(p.numel() for p in model.parameters())))
                print('COMPLETE',spec,seed,o,round(time.perf_counter()-tick,2),flush=True)
                del bank,model,opt;torch.cuda.empty_cache()
    write(out/'complete.json',dict(identity=identity,training_runs=28,checkpoints=56,
        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),python=__import__('sys').version))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();train(args.data,args.out)
