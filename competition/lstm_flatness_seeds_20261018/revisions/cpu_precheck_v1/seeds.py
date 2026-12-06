"""Independent fixed three-seed test of the already selected pure SAM recipe."""
import argparse,dataclasses,gc,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'lstm_flatness_20261018'))
import flatness as old
a=old.a
DEV=[720,864,1008];CONF=[576,1152,1439];SEEDS=[42,1903,2026];STEP=600;EPS=1e-8
METHODS={'candidate':('normal_sam005','swa50'),'control':('normal_adamw','raw')}
REFS={'bestpure':'lstm_refine_20261018/runs/cache_final/head09_alpha0p25',
      'pure9':'lstm_accuracy_next/runs/final/ensemble/equal_average',
      'published_hybrid':'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'}


def config(role,seed):
    cfg=next(c for c in old.configurations() if c.name==METHODS[role][0])
    cfg.seed=seed;return cfg


def stamp():
    paths=[ROOT/name for name in ['seeds.py','evaluate.py','checks.py','protocol.json']]
    paths += [PROJECT/name for name in old.stamp()]
    paths += [old.ROOT/'runs/registration.json',old.ROOT/'runs/frozen.json']
    return {str(p.relative_to(PROJECT)).replace('\\','/'):a.sha(p) for p in paths}


def original_paths(role,origin):
    base=old.folder(config(role,42),origin)
    return [base/f'{METHODS[role][1]}_0600.pt',base/f'{METHODS[role][1]}_0600.npy',base/'complete.json']


def validate():
    old.validate();p=a.read_json(ROOT/'protocol.json')
    assert a.read_json(ROOT/'runs/registration.json')['sources']==stamp()
    assert a.Data().fingerprint==p['data_fingerprint']
    for name,h in p['reused_seed42_sha256'].items():assert a.sha(PROJECT/name)==h,name
    return p


def folder(role,seed,origin):return ROOT/f'runs/models/{role}/{seed}/{origin}'


def state_hash(model):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()


def mean_predictions(predictions):
    assert len(predictions)==3
    values=np.stack(predictions).astype(np.float64)
    assert values.shape==(3,289,217) and np.isfinite(values).all() and (values>=0).all()
    return values.mean(axis=0)


def one_update(model,optimizer,closure,cfg,origin,step,device):
    assert cfg.name in [v[0] for v in METHODS.values()]
    return old.optimize(model,optimizer,closure,old.rng_seed(cfg.seed,origin,step),device,
                        cfg.rho if cfg.optimizer_kind=='sam005' else None)


class Ledger:
    def __enter__(self):
        self.path=ROOT/'runs/budget.json'
        self.state=a.read_json(self.path) if self.path.exists() else {'cap_seconds':1200,'charged_seconds':0.,'events':[]}
        assert 'active' not in self.state
        self.begin=time.perf_counter();self.state['active']={'epoch':time.time(),'pid':os.getpid()};a.write_json(self.path,self.state);return self
    def check(self):
        if self.state['charged_seconds']+time.perf_counter()-self.begin>self.state['cap_seconds']:raise RuntimeError('Registered GPU cap reached')
    def __exit__(self,typ,value,tb):
        seconds=time.perf_counter()-self.begin;self.state['charged_seconds']+=seconds;self.state.pop('active')
        self.state['events'].append({'seconds':seconds,'complete':typ is None,'epoch':time.time()});a.write_json(self.path,self.state)


def load_prediction(role,seed,origin):
    p=validate();assert origin in DEV,'This registered stage does not permit confirmation generation or scoring'
    if seed==42:
        weight,path,meta_path=original_paths(role,origin);meta=a.read_json(meta_path)
        assert meta['identity']['sources']==old.stamp()
        assert meta['identity']['config']==dataclasses.asdict(config(role,seed))
    else:
        out=folder(role,seed,origin);weight=out/'model.pt';path=out/'prediction.npy';meta_path=out/'complete.json';meta=a.read_json(meta_path)
        assert meta['identity']['sources']==stamp() and meta['identity']['config']==dataclasses.asdict(config(role,seed))
        assert a.sha(path)==meta['prediction_sha256'] and a.sha(weight)==meta['weight_sha256']
    value=np.load(path);assert value.shape==(289,217) and np.isfinite(value).all() and (value>=0).all()
    return value,meta,{str(v.relative_to(PROJECT)).replace('\\','/'):a.sha(v) for v in [weight,path,meta_path]}


def train(role,seed,origin):
    validate();assert seed in [1903,2026] and origin in DEV and role in METHODS
    token=a.read_json(ROOT/'runs/gpu_authorization.json')
    assert token['parent_authorized'] and token['protocol_sha256']==a.sha(ROOT/'protocol.json')
    cfg=config(role,seed);device='cuda';a.runtime(seed);data=a.Data();bank=a.Bank(data,origin,cfg,device)
    a.runtime(seed);model=a.Model(cfg).to(device);indices=old.sampler(seed,origin,len(bank.origins)-1,cfg.windows)
    identity={'sources':stamp(),'config':dataclasses.asdict(cfg),'role':role,'origin':origin,'data':data.fingerprint,
              'steps':STEP,'initial_state_sha256':state_hash(model),'sampler_sha256':hashlib.sha256(indices.numpy().tobytes()).hexdigest()}
    out=folder(role,seed,origin)
    if (out/'complete.json').exists():assert a.read_json(out/'complete.json')['identity']==identity;return
    assert not any(out.glob('*.pt')),'Record interrupted recovery before overwriting any checkpoint'
    out.mkdir(parents=True,exist_ok=True);optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
    averaged=old.Averages();history=[];losses=[]
    with Ledger() as ledger:
        torch.cuda.reset_peak_memory_stats()
        for step in range(1,STEP+1):
            ledger.check();batch=bank.batch(indices[step-1].to(device))
            closure=lambda:a.loss(model(batch),batch,cfg,bank.scales)
            info=one_update(model,optimizer,closure,cfg,origin,step,device)
            averaged.update(model,step);losses.append(info['first_loss'])
            if step in [100,600]:
                history.append({'step':step,'mean_last100_loss':float(np.mean(losses[-100:])),**info})
                print(json.dumps({'role':role,'seed':seed,'origin':origin,'step':step,'seconds':time.perf_counter()-ledger.begin}),flush=True)
        state=averaged.swa if role=='candidate' else model.state_dict()
        assert averaged.swa_count==56 and averaged.ema_count==551
        restored=a.Model(cfg).to(device);restored.load_state_dict(state);prediction=a.infer(restored,bank)
        assert prediction.shape==(289,217) and np.isfinite(prediction).all() and (prediction>=0).all()
        np.save(out/'prediction.npy',prediction)
        torch.save({'state_dict':state,'identity':identity,'readout':METHODS[role][1],'macro_step':STEP,
                    'optimizer_updates':STEP,'forward_backward_passes':STEP*(2 if role=='candidate' else 1),
                    'ema_count':551,'swa_count':56},out/'model.pt')
        a.write_json(out/'complete.json',{'identity':identity,'history':history,'prediction_sha256':a.sha(out/'prediction.npy'),
            'weight_sha256':a.sha(out/'model.pt'),'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
            'seconds':time.perf_counter()-ledger.begin,'environment':{'torch':str(torch.__version__),'numpy':np.__version__,'cuda':torch.version.cuda,
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'cudnn_benchmark':torch.backends.cudnn.benchmark,'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32}})
    del model,restored,bank,averaged;gc.collect();torch.cuda.empty_cache()


def audit(device):
    validate();a.runtime();checks=[];ledger=Ledger() if device=='cuda' else None
    if ledger:ledger.__enter__()
    try:
        for origin in DEV:
            data=a.Data();changed=a.Data();changed.values[origin:]*=19
            bank=a.Bank(data,origin,config('candidate',42),device,training=False)
            other=a.Bank(changed,origin,config('candidate',42),device,training=False)
            for role in METHODS:
                for seed in SEEDS:
                    if ledger:ledger.check()
                    saved,meta,hashes=load_prediction(role,seed,origin)
                    weight=original_paths(role,origin)[0] if seed==42 else folder(role,seed,origin)/'model.pt'
                    cp=torch.load(weight,map_location=device,weights_only=True);model=a.Model(config(role,seed)).to(device)
                    model.load_state_dict(cp['state_dict']);pred=a.infer(model,bank)
                    if device=='cuda':np.testing.assert_array_equal(pred,saved)
                    np.testing.assert_array_equal(pred,a.infer(model,other))
                    checks.append({'role':role,'seed':seed,'origin':origin,'input_hashes':hashes,
                                   'max_abs_reload_error':float(np.max(np.abs(pred-saved))),'future_modified_identical':True})
        a.write_json(ROOT/f'runs/audit_{device}.json',{'sources':stamp(),'checks':checks,'count':len(checks),'device':device})
        print(json.dumps({'checks':len(checks),'max_reload_error':max(x['max_abs_reload_error'] for x in checks)}),flush=True)
    finally:
        if ledger:ledger.__exit__(*sys.exc_info())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['screen','audit']);parser.add_argument('--device',choices=['cpu','cuda'],default='cuda');args=parser.parse_args()
    if args.mode=='audit':audit(args.device)
    else:
        for role in METHODS:
            for seed in [1903,2026]:
                for origin in DEV:train(role,seed,origin)
