"""Per-grid normalized weighted-log surrogate; official MAPE selects results.

Weighting by 1/y gives the desired weighted median, but global unnormalized
weighted-log training can neglect high-scale grids. A prefix harmonic scale
balances gradient magnitudes. This surrogate is NOT the official MAPE loss.
"""
from round10_mape import *

class LogModel(core.Model):
    def forward(self,b):return forward(self,b)['point'].clamp(-12,23)

def infer_log(m,bank):
    m.eval()
    with torch.no_grad():p=m(bank.batch(predict=True)).exp().clamp_min(1).squeeze(0).T.double().cpu().numpy()
    assert p.shape==(289,273) and np.isfinite(p).all();return p

def train_log(arm,o,seed):
    core.runtime(seed);torch.use_deterministic_algorithms(True);d=Data()
    cfg=core.Config(cells=273,name=arm,width=64,head='point',transform='log',peers=True,prior=.5,dropout=.2,lr=3e-4,windows=4,seed=seed)
    folder=OUT/'lstm'/arm/f's{seed}'/str(o);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    bank=core.Bank(d,o,cfg,'cuda');positive=bank.raw>0
    harmonic=positive.sum(0)/(torch.where(positive,1/bank.raw.clamp_min(1),0).sum(0).clamp_min(1e-12))
    harmonic=harmonic.clamp_min(1)[None,:,None]
    m=LogModel(cfg).cuda();opt=torch.optim.AdamW(m.parameters(),lr=cfg.lr,weight_decay=.03);ema=None
    steps=250 if o<1008 else 1500;curve=[];tick=time.perf_counter()
    for step in range(1,steps+1):
        m.train();b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
        loc=m(b);y=b['y'];w=b['weight']*(y>0);den=w.sum().clamp_min(1)
        surrogate=((loc-y.clamp_min(1).log()).abs()*harmonic/y.clamp_min(1)*w).sum()/den
        exact=((loc.exp()-y).abs()/y.clamp_min(1)*w).sum()/den
        objective=surrogate+(.2*exact if arm=='normalized_log_mix' else 0)
        opt.zero_grad(set_to_none=True);assert torch.isfinite(objective);objective.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        if step>=50:
            if ema is None:ema=copy.deepcopy(m.state_dict())
            else:
                with torch.no_grad():
                    for k,v in m.state_dict().items():ema[k].lerp_(v,.02)
        if step in [250,750,1500]:
            current=copy.deepcopy(m.state_dict());m.load_state_dict(ema);p=infer_log(m,bank)
            np.save(folder/f'prediction{step}.npy',p);torch.save(dict(state_dict=m.state_dict(),config=dataclasses.asdict(cfg),arm=arm,origin=o,step=step),folder/f'step{step}.pt')
            fresh=LogModel(cfg).cuda();fresh.load_state_dict(torch.load(folder/f'step{step}.pt',weights_only=True)['state_dict']);np.testing.assert_array_equal(p,infer_log(fresh,bank));del fresh;m.load_state_dict(current)
            scores=evaluate(d,o,p) if o<1728 else None;row=dict(step=step,seconds=time.perf_counter()-tick,loss=float(objective.detach()),scores=scores);curve.append(row);write(folder/'curve.json',curve)
            print('LOGRISK10',arm,seed,o,step,scores['MAPE'] if scores else None,flush=True)
    write(folder/'complete.json',dict(config=dataclasses.asdict(cfg),origin=o,seed=seed,steps=steps,source=sha(__file__),data=d.fingerprint,reload_exact=True,history=curve,seconds=time.perf_counter()-tick))
    del bank,m,opt,ema;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--arm',default='normalized_log',choices=['normalized_log','normalized_log_mix']);a.add_argument('--seed',type=int,default=42);a.add_argument('--origins',default=','.join(map(str,ORIGINS)));args=a.parse_args()
    for o in map(int,args.origins.split(',')):train_log(args.arm,o,args.seed)
