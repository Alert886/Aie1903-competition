"""Raw-scale MAE/RMSE LSTM specialists; no percentage-error loss or external teacher."""
import os
os.environ['TRACK']='cell30';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from common import *
import argparse,copy,dataclasses,time
import torch
from torch import nn
import scratch_core as core
from round27_specialists import forward,runtime

OUT=ROOT.parent/'round30_cell30_dual_20261103'
ORIGINS=[576,720,864,1008,1152,1439];ALL=ORIGINS+[1728]
CONFIGS=[dict(name='asinh64_equal',transform='asinh',width=64,mae_weight=.5),
         dict(name='asinh64_mae75',transform='asinh',width=64,mae_weight=.75),
         dict(name='asinh128_equal',transform='asinh',width=128,mae_weight=.5),
         dict(name='log64_equal',transform='log',width=64,mae_weight=.5)]
STEPS=[100,200,400,800]

class Model(core.Model):
    def forward(self,b):
        loc=forward(self,b)['point']
        if self.cfg.transform=='asinh':return torch.sinh(loc.clamp(0,12))*b['scale'][None,:,None]
        return torch.expm1(loc.clamp(0,23))

def objective(p,b,scale,weight):
    w=b['weight'].expand_as(p);e=p-b['y'];den=w.sum()
    mae=(abs(e)*w).sum()/den/scale['MAE']
    rmse=torch.sqrt((e.square()*w).sum()/den+1)/scale['RMSE']
    return weight*mae+(1-weight)*rmse

def infer(model,bank):
    model.eval()
    with torch.inference_mode():p=model(bank.batch(predict=True))[0].T.double().cpu().numpy()
    assert p.shape==(289,30) and np.isfinite(p).all() and p.min()>=0
    return p

def train(spec,seed):
    d=Data();cfg=core.Config(cells=30,width=spec['width'],transform=spec['transform'],head='point',peers=True,prior=1.,
        dropout=.15,lr=3e-4,windows=4,seed=seed)
    for o in ALL:
        folder=OUT/f'neural/{spec["name"]}/s{seed}/{o}';folder.mkdir(parents=True,exist_ok=True)
        identity=dict(config=dataclasses.asdict(cfg),spec=spec,origin=o,steps=STEPS,source=sha(__file__),core=sha(ROOT/'scratch_core.py'),data=d.fingerprint)
        if (folder/'complete.json').exists():assert read(folder/'complete.json')['identity']==identity;continue
        tick=time.monotonic();runtime(seed);bank=core.Bank(d,o,cfg,'cuda');model=Model(cfg).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
        if o==576:
            batch=bank.batch(torch.tensor([0],device='cuda'));model.eval();model.lstm.train()
            before=float(objective(model(batch),batch,bank.scales,spec['mae_weight']).detach())
            for _ in range(25):
                opt.zero_grad();loss=objective(model(batch),batch,bank.scales,spec['mae_weight']);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
            after=float(objective(model(batch),batch,bank.scales,spec['mae_weight']).detach());assert after<before
            altered=copy.deepcopy(d);altered.values[o:]=1e12;other=core.Bank(altered,o,cfg,'cuda')
            np.testing.assert_array_equal(infer(model,bank),infer(model,other));del other
            write(folder/'learning_check.json',dict(before=before,after=after,future_prefix_invariance=True))
            runtime(seed);model=Model(cfg).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
        ema=None;curve=[];n=len(bank.origins)-1
        for step in range(1,max(STEPS)+1):
            edges=np.linspace(0,n,cfg.windows+1).astype(int)
            ids=torch.tensor([np.random.randint(l,max(l+1,r)) for l,r in zip(edges[:-1],edges[1:])],device='cuda')
            batch=bank.batch(ids);model.train();opt.zero_grad(set_to_none=True)
            loss=objective(model(batch),batch,bank.scales,spec['mae_weight']);assert torch.isfinite(loss)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
            if step>=50:
                if ema is None:ema=copy.deepcopy(model.state_dict())
                else:
                    with torch.no_grad():
                        for k,v in model.state_dict().items():ema[k].lerp_(v,.03)
            if step%100==0:curve.append(dict(step=step,loss=float(loss.detach()),seconds=time.monotonic()-tick))
            if step in STEPS:
                raw=copy.deepcopy(model.state_dict());model.load_state_dict(ema);p=infer(model,bank)
                np.save(folder/f'prediction{step}.npy',p)
                torch.save(dict(state_dict=model.state_dict(),config=dataclasses.asdict(cfg),spec=spec,step=step,origin=o),folder/f'weights{step}.pt')
                model.load_state_dict(torch.load(folder/f'weights{step}.pt',weights_only=True)['state_dict'])
                np.testing.assert_array_equal(p,infer(model,bank));model.load_state_dict(raw)
                print('NEURAL30',spec['name'],seed,o,step,curve[-1],flush=True)
        write(folder/'complete.json',dict(identity=identity,curve=curve,reload_exact=True,seconds=time.monotonic()-tick,
            parameters=sum(p.numel() for p in model.parameters())))
        del bank,model,opt,ema;torch.cuda.empty_cache()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name');parser.add_argument('--seed',type=int);args=parser.parse_args()
    for spec in CONFIGS:
        if args.name and args.name!=spec['name']:continue
        for seed in [42,1903] if args.seed is None else [args.seed]:train(spec,seed)
