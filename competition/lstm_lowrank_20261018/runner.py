"""Pure LSTM with prefix-only spatial residual regularization; bounded DEV stage."""
import argparse,dataclasses,gc,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'lstm_flatness_20261018'))
import flatness as previous
from regularizer import history_basis,penalty,combined
a=previous.a
DEV=[720,864,1008];CONF=[576,1152,1439];SEEDS=[42,1903,2026];STEPS=[100,600];EPS=1e-8
REFS={'bestpure':'lstm_refine_20261018/runs/cache_final/head09_alpha0p25',
      'pure9':'lstm_accuracy_next/runs/final/ensemble/equal_average'}


@dataclasses.dataclass
class Config(a.Config):
    regularizer_kind:str='none'
    strength:float=0.
    rank:int=8
    diagnostic_only:bool=True


def configurations():
    out=[Config(name='none',head='normal',prior=.5,peers=True)]
    for kind in ['isotropic','orthogonal']:
        for strength in [.03,.3]:
            out.append(Config(name=f'{kind}_{str(strength).replace(".","p")}',head='normal',prior=.5,peers=True,
                              regularizer_kind=kind,strength=strength,diagnostic_only=kind!='orthogonal'))
    return out


def stamp():
    files=[ROOT/p for p in ['runner.py','evaluate.py','checks.py','regularizer.py','protocol.json']]
    files.extend(PROJECT/p for p in previous.stamp());files.append(previous.ROOT/'runs/registration.json')
    return {str(p.relative_to(PROJECT)).replace('\\','/'):a.sha(p) for p in files}


def validate():
    previous.validate();p=a.read_json(ROOT/'protocol.json')
    assert p['data_fingerprint']==a.Data().fingerprint
    assert a.read_json(ROOT/'runs/registration.json')['sources']==stamp()
    return p


def cache_features(data,origin):
    """One row per temporal sample, all217 cells. Never uses targets for PCA."""
    assert origin in DEV;cutoffs=list(range(288,origin,6));prefix=np.array(data.values[:origin],dtype=np.float64,order='C',copy=True)
    identity={'origin':origin,'sample_cutoffs':cutoffs,'lookback':288,'rank':8,'columns':data.fingerprint['columns'],
              'prefix_bytes_sha256':hashlib.sha256(prefix.tobytes()).hexdigest(),
              'builder_sha256':a.sha(__file__),'regularizer_sha256':a.sha(ROOT/'regularizer.py')}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    path=ROOT/f'runs/features/{origin}/{key}.npz';meta_path=path.with_suffix('.json')
    if path.exists():
        meta=a.read_json(meta_path);assert meta['identity']==identity and a.sha(path)==meta['array_sha256']
    else:
        us=[];scales=[];history_hashes=[]
        for cutoff in cutoffs:
            history=np.array(prefix[cutoff-288:cutoff],dtype=np.float64,order='C',copy=True)
            u,scale=history_basis(history,8);us.append(u);scales.append(scale)
            history_hashes.append(hashlib.sha256(history.tobytes()).hexdigest())
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,cutoffs=np.array(cutoffs,dtype=np.int64),basis=np.stack(us),scale=np.stack(scales))
        a.write_json(meta_path,{'identity':identity,'history_bytes_sha256':history_hashes,'array_sha256':a.sha(path)})
    with np.load(path,allow_pickle=False) as z:
        assert z['basis'].shape==(len(cutoffs),217,8) and z['scale'].shape==(len(cutoffs),217)
        assert np.array_equal(z['cutoffs'],cutoffs)
        return z['basis'].copy(),z['scale'].copy(),path


class Bank(a.Bank):
    def __init__(self,data,origin,cfg,device,training=True):
        super().__init__(data,origin,cfg,device,training=training)
        self.cache_path=None
        if training:
            basis,scale,self.cache_path=cache_features(data,origin)
            assert self.origins[:-1]==list(range(288,origin,6))
            self.pca_basis=torch.tensor(basis,dtype=torch.float32,device=device)
            self.pca_scale=torch.tensor(scale,dtype=torch.float32,device=device)
    def batch(self,ids=None,predict=False):
        result=super().batch(ids=ids,predict=predict)
        assert result['x'].shape[1]==217,'Every temporal sample must contain all cells in canonical order'
        if not predict:result.update(pca_basis=self.pca_basis[ids],pca_scale=self.pca_scale[ids])
        return result


def objective(out,b,cfg,scales,return_parts=False):
    original=a.loss(out,b,cfg,scales)
    if cfg.strength==0:
        return (original,original,original.detach()*0) if return_parts else original
    wm=b['x'].mean(-1,keepdim=True)
    center=cfg.prior*b['base']+(1-cfg.prior)*(wm*b['sd'][None,:,None]+b['mu'][None,:,None])
    reg=penalty(out['location'],center,b['pca_scale'],b['weight'],b['pca_basis'],cfg.regularizer_kind)
    result=combined(original,reg,cfg.strength)
    return (result,original,reg) if return_parts else result


def state_hash(model):return hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest()
def folder(cfg,origin):return ROOT/f'runs/models/{cfg.name}/{cfg.seed}/{origin}'


class Ledger:
    def __enter__(self):
        self.path=ROOT/'runs/budget.json';self.state=a.read_json(self.path) if self.path.exists() else {'cap_seconds':1800,'charged_seconds':0.,'events':[]}
        assert 'active' not in self.state
        self.begin=time.perf_counter();self.state['active']={'epoch':time.time(),'pid':os.getpid()};a.write_json(self.path,self.state);return self
    def check(self):
        if self.state['charged_seconds']+time.perf_counter()-self.begin>=self.state['cap_seconds']:raise RuntimeError('Registered GPU stage cap reached')
    def __exit__(self,typ,value,tb):
        sec=time.perf_counter()-self.begin;self.state['charged_seconds']+=sec;self.state.pop('active')
        self.state['events'].append({'seconds':sec,'complete':typ is None,'epoch':time.time()});a.write_json(self.path,self.state)


def train(cfg,origin):
    validate();assert origin in DEV and cfg.seed in SEEDS and cfg.name in [c.name for c in configurations()]
    token=a.read_json(ROOT/'runs/gpu_authorization.json');assert token['parent_authorized'] and token['protocol_sha256']==a.sha(ROOT/'protocol.json')
    cpu=a.read_json(ROOT/'runs/cpu_checks.json');assert cpu['passed'] and cpu['sources']==stamp()
    a.runtime(cfg.seed);data=a.Data();bank=Bank(data,origin,cfg,'cuda')
    a.runtime(cfg.seed);model=a.Model(cfg).cuda();indices=previous.sampler(cfg.seed,origin,len(bank.origins)-1,cfg.windows)
    identity={'sources':stamp(),'config':dataclasses.asdict(cfg),'origin':origin,'data':data.fingerprint,'checkpoints':STEPS,
              'initial_state_sha256':state_hash(model),'sampler_sha256':hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
              'feature_cache':str(bank.cache_path.relative_to(ROOT)).replace('\\','/'),'feature_cache_sha256':a.sha(bank.cache_path)}
    out=folder(cfg,origin)
    if (out/'complete.json').exists():assert a.read_json(out/'complete.json')['identity']==identity;return
    assert not any(out.glob('*.pt')),'Interrupted checkpoint recovery must be recorded before overwrite'
    out.mkdir(parents=True,exist_ok=True);opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01);history=[]
    with Ledger() as ledger:
        torch.cuda.reset_peak_memory_stats()
        for step in range(1,max(STEPS)+1):
            ledger.check();b=bank.batch(indices[step-1].cuda());last={}
            def closure():
                total,original,reg=objective(model(b),b,cfg,bank.scales,return_parts=True)
                last.update(original_loss=float(original.detach()),regularization=float(reg.detach()),weighted_regularization=cfg.strength*float(reg.detach()))
                return total
            info=previous.optimize(model,opt,closure,previous.rng_seed(cfg.seed,origin,step),'cuda',None)
            if step in STEPS:
                pred=a.infer(model,bank);assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
                path=out/f'step{step:04}';np.save(str(path)+'.npy',pred)
                torch.save({'state_dict':model.state_dict(),'identity':identity,'step':step},str(path)+'.pt')
                row={'step':step,'seconds':time.perf_counter()-ledger.begin,**last,**info};history.append(row)
                print(json.dumps({'config':cfg.name,'seed':cfg.seed,'origin':origin,**row}),flush=True)
        a.write_json(out/'complete.json',{'identity':identity,'history':history,'parameters':sum(p.numel() for p in model.parameters()),
            'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'environment':{'torch':str(torch.__version__),'numpy':np.__version__,'cuda':torch.version.cuda,
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'cudnn_benchmark':torch.backends.cudnn.benchmark,'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32}})
    del model,bank;gc.collect();torch.cuda.empty_cache()


def load(cfg,origin,step):
    validate();out=folder(cfg,origin);meta=a.read_json(out/'complete.json')
    assert meta['identity']['sources']==stamp() and meta['identity']['config']==dataclasses.asdict(cfg)
    assert a.sha(ROOT/meta['identity']['feature_cache'])==meta['identity']['feature_cache_sha256']
    value=np.load(out/f'step{step:04}.npy',allow_pickle=False);assert value.shape==(289,217) and np.isfinite(value).all() and (value>=0).all()
    hashes={str(p.relative_to(ROOT)).replace('\\','/'):a.sha(p) for p in [out/f'step{step:04}.pt',out/f'step{step:04}.npy',out/'complete.json']}
    return value,meta,hashes


def audit(device):
    validate();a.runtime();checks=[];ledger=Ledger() if device=='cuda' else None
    if ledger:ledger.__enter__()
    try:
        for origin in DEV:
            data=a.Data();changed=a.Data();changed.values[origin:]*=19
            bank=Bank(data,origin,configurations()[0],device,training=False);other=Bank(changed,origin,configurations()[0],device,training=False)
            for cfg in configurations():
                for seed in SEEDS:
                    cfg.seed=seed
                    for step in STEPS:
                        if ledger:ledger.check()
                        saved,meta,hashes=load(cfg,origin,step);cp=torch.load(folder(cfg,origin)/f'step{step:04}.pt',map_location=device,weights_only=True)
                        assert cp['identity']==meta['identity'] and cp['step']==step
                        model=a.Model(cfg).to(device);model.load_state_dict(cp['state_dict']);pred=a.infer(model,bank)
                        if device=='cuda':np.testing.assert_array_equal(pred,saved)
                        np.testing.assert_array_equal(pred,a.infer(model,other))
                        checks.append({'config':cfg.name,'seed':seed,'origin':origin,'step':step,'input_hashes':hashes,
                                       'reload_max_abs_error':float(np.max(np.abs(pred-saved))),'future_modified_identical':True})
        a.write_json(ROOT/f'runs/audit_{device}.json',{'sources':stamp(),'count':len(checks),'checks':checks,'device':device})
        print(json.dumps({'reload_count':len(checks),'max_reload_error':max(x['reload_max_abs_error'] for x in checks)}))
    finally:
        if ledger:ledger.__exit__(*sys.exc_info())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','screen','audit']);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');args=p.parse_args()
    if args.mode=='prepare':
        validate();data=a.Data()
        for origin in DEV:print({'origin':origin,'cache':str(cache_features(data,origin)[2])})
    elif args.mode=='audit':audit(args.device)
    else:
        for cfg in configurations():
            for seed in SEEDS:
                cfg.seed=seed
                for origin in DEV:train(cfg,origin)
