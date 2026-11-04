"""Round17 independent loss specialists. Public prefix data; no portal labels."""
import os
os.environ['TRACK']='grid273'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from common import *
import argparse, copy, dataclasses, time
from functools import lru_cache

OUT=ROOT.parent/'round17_specialists_20261103'
ORIGINS=[576,720,864,1008,1152,1439]
ALL=ORIGINS+[1728]
TASKS=['mae','rmse','mape','masked1e4','masked1e5','masked_joint']
FLOORS=dict(mae=0.,rmse=0.,mape=1.,masked1e4=1e4,masked1e5=1e5,masked_joint=1e4)
KEY=dict(zip(TASKS[:5],KEYS))

def load(o):
    with np.load(OUT/'prepared'/f'{o}.npz') as f:return {k:f[k] for k in f.files}

def prepare():
    d=Data();records=[]
    for o in ALL:
        with np.load(ROOT.parent/f'round09_20261102/prepared/{o}.npz') as f:a={k:f[k] for k in ['q','m']}
        with np.load(ROOT.parent/f'round16_grid273_20261102/prepared/{o}.npz') as f:a['p']=f['p']
        a['b']=np.load(ROOT.parent/f'round16_grid273_20261102/support/regime_blocks_p0.001_clock_support/prediction_{o}.npy')
        a['m_best']=np.load(ROOT.parent/f'round10_20261102/candidates/new_lstm_toto_guarded/prediction_{o}.npy')
        path=OUT/'prepared'/f'{o}.npz';path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**a)
        records.append(dict(origin=o,sha256=sha(path)))
    write(OUT/'inputs.json',dict(records=records,data=d.fingerprint,source=sha(__file__),exposed_history=True))

@lru_cache(maxsize=1)
def assessment_context():
    d=Data()
    refs=[evaluate(d,o,load(o)['b']) for o in ORIGINS]
    oldm=[evaluate(d,o,load(o)['m']) for o in ORIGINS]
    return d,refs,oldm

def assess(ps):
    d,refs,oldm=assessment_context();scores=[evaluate(d,o,ps[o]) for o in ORIGINS]
    return dict(scores=scores,comparison=compare(scores,refs),vs_old_mape=compare(scores,oldm),
                mean_metrics={k:float(np.mean([s[k] for s in scores])) for k in KEYS})

def empirical(v,o,radius):
    """Five Bayes decisions of the same clock-weighted empirical distribution."""
    v=v[:o];order=np.argsort(v,axis=0,kind='stable');values=np.take_along_axis(v,order,axis=0)
    masks=[np.ones_like(values),np.where(values>0,1/np.maximum(values,1),0),
           np.where(values>=1e4,1/np.maximum(values,1),0),np.where(values>=1e5,1/np.maximum(values,1),0)]
    result={k:[] for k in TASKS[:5]};cells=np.arange(v.shape[1])
    for h in range(288):
        distance=abs(order%288-(o+h)%288);distance=np.minimum(distance,288-distance)
        weights=np.maximum(1-distance/(radius+1),0)+8/o
        result['rmse'].append((weights*values).sum(0)/weights.sum(0))
        for name,mask in zip(['mae','mape','masked1e4','masked1e5'],masks):
            w=weights*mask;total=w.sum(0);ix=(w.cumsum(0)<total[None]/2).sum(0).clip(0,o-1)
            result[name].append(np.where(total>0,np.maximum(values[ix,cells],FLOORS[name]),FLOORS[name]))
    return {k:np.stack(v+[v[0]]) for k,v in result.items()}

def empirical_run():
    d=Data()
    for radius in [36,144]:
        predictions={k:{} for k in TASKS[:5]}
        for o in ALL:
            pp=empirical(d.values,o,radius)
            for task,p in pp.items():predictions[task][o]=p
            print('EMPIRICAL',radius,o,flush=True)
        for task,ps in predictions.items():
            folder=OUT/'empirical'/f'{task}_r{radius}';folder.mkdir(parents=True,exist_ok=True)
            for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
            result=dict(task=task,radius=radius,source=sha(__file__),**assess(ps));write(folder/'result.json',result)
            print('SPECIALIST',task,'empirical',radius,result['mean_metrics'],flush=True)

def train(task,seed,steps,origins):
    import torch
    from torch import nn
    import scratch_core as core
    from round10_mape import forward as deterministic_forward
    core.runtime(seed);torch.use_deterministic_algorithms(True)
    cfg=core.Config(cells=273,width=64,head='point',transform='log',peers=True,prior=1.,
                    dropout=.15,lr=3e-4,windows=4,seed=seed)
    floor=FLOORS[task]
    class Model(core.Model):
        def forward(self,b):
            return floor+deterministic_forward(self,b)['point'].clamp(-12,23).exp()
    def objective(p,b):
        y=b['y'];w=b['weight'].expand_as(y);e=(p-y).abs()
        if task=='mae':return (e*w).sum()/w.sum()/1e5
        if task=='rmse':return (e.square()*w).sum()/w.sum()/1e12
        thresholds=[0] if task=='mape' else [1e4,1e5] if task=='masked_joint' else [floor]
        terms=[]
        for threshold in thresholds:
            sub=w*((y>0) if threshold==0 else (y>=threshold))
            terms.append((e/y.clamp_min(1)*sub).sum()/sub.sum().clamp_min(1))
        return torch.stack(terms).mean()
    def infer(m,bank):
        m.eval()
        with torch.inference_mode():p=m(bank.batch(predict=True)).squeeze(0).T.double().cpu().numpy()
        assert p.shape==(289,273) and np.isfinite(p).all() and (p>=floor).all()
        return p
    d=Data();folder=OUT/'lstm'/task/f's{seed}_steps{steps}';folder.mkdir(parents=True,exist_ok=True)
    for o in origins:
        dest=folder/str(o);dest.mkdir(exist_ok=True)
        if (dest/'complete.json').exists():continue
        core.runtime(seed);tick=time.monotonic();bank=core.Bank(d,o,cfg,'cuda')
        if floor:
            bank.base=(bank.base.exp()-floor).clamp_min(max(1.,floor*.1)).log()
        m=Model(cfg).cuda();opt=torch.optim.AdamW(m.parameters(),lr=cfg.lr,weight_decay=.01)
        if o==576:
            checkbatch=bank.batch(torch.tensor([0],device='cuda'))
            m.eval();m.lstm.train();before=float(objective(m(checkbatch),checkbatch).detach())
            altered={k:v.clone() if torch.is_tensor(v) else v for k,v in checkbatch.items()}
            altered['y'].masked_fill_(~altered['mask'].expand_as(altered['y']),1e10)
            torch.testing.assert_close(objective(m(checkbatch),checkbatch),objective(m(altered),altered),rtol=0,atol=0)
            for _ in range(25):
                opt.zero_grad();value=objective(m(checkbatch),checkbatch);value.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
            after=float(objective(m(checkbatch),checkbatch).detach());assert after<before,(task,before,after)
            write(dest/'learning_check.json',dict(overfit_before=before,overfit_after=after,invisible_labels=True))
            # Checks must not change the seeded experimental initialization.
            core.runtime(seed);m=Model(cfg).cuda();opt=torch.optim.AdamW(m.parameters(),lr=cfg.lr,weight_decay=.01)
        ema=None;curve=[];n=len(bank.origins)-1
        for step in range(1,steps+1):
            # Equal-width origin strata reduce repeated samples of one regime.
            boundaries=np.linspace(0,n,cfg.windows+1).astype(int)
            ids=torch.tensor([np.random.randint(l,max(l+1,r)) for l,r in zip(boundaries[:-1],boundaries[1:])],device='cuda')
            b=bank.batch(ids);m.train();opt.zero_grad(set_to_none=True);loss=objective(m(b),b)
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
            if step>=50:
                if ema is None:ema=copy.deepcopy(m.state_dict())
                else:
                    with torch.no_grad():
                        for k,v in m.state_dict().items():ema[k].lerp_(v,.03)
            if step%100==0 or step==steps:
                curve.append(dict(step=step,loss=float(loss.detach()),seconds=time.monotonic()-tick))
                print('TRAIN17',task,seed,o,curve[-1],flush=True)
        if ema is not None:m.load_state_dict(ema)
        p=infer(m,bank);np.save(folder/f'prediction_{o}.npy',p)
        checkpoint=dict(state_dict=m.state_dict(),config=dataclasses.asdict(cfg),task=task,steps=steps,origin=o,floor=floor)
        torch.save(checkpoint,dest/'weights.pt')
        fresh=Model(cfg).cuda();fresh.load_state_dict(torch.load(dest/'weights.pt',weights_only=True)['state_dict'])
        np.testing.assert_array_equal(p,infer(fresh,bank))
        write(dest/'complete.json',dict(task=task,seed=seed,steps=steps,origin=o,curve=curve,seconds=time.monotonic()-tick,
             source=sha(__file__),core=sha(ROOT/'scratch_core.py'),forward=sha(ROOT/'round10_mape.py'),config=dataclasses.asdict(cfg),
             data=d.fingerprint,reload_exact=True,parameters=sum(x.numel() for x in m.parameters()),
             scores=evaluate(d,o,p) if o<1728 else None))
        del bank,m,fresh,opt,ema;torch.cuda.empty_cache()
    if all((folder/f'prediction_{o}.npy').exists() for o in ALL):
        ps={o:np.load(folder/f'prediction_{o}.npy') for o in ALL}
        result=dict(task=task,seed=seed,steps=steps,**assess(ps));write(folder/'result.json',result)
        (OUT/'submissions').mkdir(exist_ok=True);csv(d,ps[1728],OUT/'submissions'/f'grid273_R17_LSTM_{task}_s{seed}.csv')
        print('SPECIALIST_COMPLETE',task,result['mean_metrics'],flush=True)

def checks():
    d=Data();v=d.values.copy();a=empirical(v,576,36);v[576:]=1e12;b=empirical(v,576,36)
    for k in a:
        np.testing.assert_array_equal(a[k],b[k]);np.testing.assert_array_equal(a[k][0],a[k][288])
        assert (a[k]>=FLOORS[k]).all()
    y=d.values[576:865];p=load(576)['b']
    for threshold,key in [(1e4,KEYS[3]),(1e5,KEYS[4])]:
        assert metrics(y,np.maximum(p,threshold))[key]<=metrics(y,p)[key]+1e-10
    write(OUT/'checks_empirical.json',dict(prefix_invariance=True,step289=True,threshold_projection=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','empirical','train','checks']);p.add_argument('--task',choices=TASKS,default='mae')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=600);p.add_argument('--origins',default=','.join(map(str,ALL)));a=p.parse_args()
    if a.command=='train':train(a.task,a.seed,a.steps,list(map(int,a.origins.split(','))))
    else:{'prepare':prepare,'empirical':empirical_run,'checks':checks}[a.command]()
