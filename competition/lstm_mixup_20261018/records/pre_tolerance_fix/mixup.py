"""Original-data-only, randomly initialized LSTM with raw trajectory mixup."""
import argparse, copy, dataclasses, gc, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent; PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'lstm_accuracy_next'))
import accuracy as a
DEV=[720,864,1008]; CONF=[576,1152,1439]; ALL=[576,720,864,1008,1152,1439,1728]
SEEDS=[42,1903,2026]; STEPS=[100,300,1000]
RECIPES=['none','random02','similar02','similar08']
PANELS=8


@dataclasses.dataclass
class Config(a.Config):
    recipe:str='none'


def configurations():
    return [Config(name=f'{head}_{recipe}',head=head,prior=0. if head=='point' else .5,
                   peers=True,recipe=recipe) for head in ['point','mq','normal'] for recipe in RECIPES]


def stamp():
    paths=[ROOT/'mixup.py',ROOT/'evaluate.py',ROOT/'protocol.json',
           PROJECT/'lstm_accuracy_next/accuracy.py',PROJECT/'lstm_pure_next/pure_lstm.py',
           PROJECT/'lstm_scratch/lstm_lab/core.py']
    return {str(p.relative_to(PROJECT)).replace('\\','/'):a.sha(p) for p in paths}


def validate():
    registration=a.read_json(ROOT/'runs/registration.json')
    assert registration['sources']==stamp()
    protocol=a.read_json(ROOT/'protocol.json')
    assert protocol['data_fingerprint']==a.Data().fingerprint
    return protocol


def matrix(raw,recipe,seed,origin,panel):
    """A symmetric row-stochastic pairing matrix fit on one fold's prefix only."""
    assert recipe in RECIPES and raw.shape==(origin,217)
    m=np.eye(217,dtype=np.float64)
    if recipe=='none' or panel==0:return m,[]
    pairing=np.random.default_rng(seed*100000+origin*10+panel)
    coefficient=np.random.default_rng(seed*1000000+origin*100+panel)
    alpha=.8 if recipe=='similar08' else .2
    lambdas=coefficient.beta(alpha,alpha,108);lambdas=np.maximum(lambdas,1-lambdas)
    z=np.log1p(raw);z=(z-z.mean(0))/np.maximum(z.std(0),1e-8)
    corr=np.clip(z.T@z/origin,-1,1)
    level=np.log(np.maximum(np.median(raw,axis=0),1.))
    distance=1-corr+np.square((level[:,None]-level[None,:])/np.log(2.))
    order=pairing.permutation(217);unused=set(range(217));pairs=[]
    for i in order:
        i=int(i)
        if i not in unused:continue
        unused.remove(i)
        candidates=np.array(sorted(unused),dtype=int)
        if recipe.startswith('similar'):
            candidates=candidates[(np.abs(level[candidates]-level[i])<=np.log(2.))&(corr[i,candidates]>=.5)]
            candidates=candidates[np.argsort(distance[i,candidates],kind='stable')[:8]]
        if not len(candidates):continue
        j=int(pairing.choice(candidates));unused.remove(j)
        lam=float(lambdas[len(pairs)])
        m[i,i]=m[j,j]=lam;m[i,j]=m[j,i]=1-lam
        pairs.append({'i':i,'j':j,'lambda':lam,'prefix_log_correlation':float(corr[i,j]),
                      'prefix_median_ratio':float(np.exp(level[i]-level[j]))})
    assert np.allclose(m.sum(0),1) and np.allclose(m.sum(1),1) and (m>=0).all()
    return m,pairs


def augmented(data,origin,m):
    # Drop all future values from this training view, rather than carrying them.
    result=copy.copy(data);result.values=data.values[:origin]@m.T
    np.testing.assert_allclose(result.values.sum(1),data.values[:origin].sum(1),rtol=1e-13)
    return result


def bank_folder(recipe,seed,origin):return ROOT/f'runs/banks/{recipe}/{seed}/{origin}'


def prepare_banks(recipe,seed,origin):
    validate();data=a.Data();out=bank_folder(recipe,seed,origin)
    identity={'sources':stamp(),'recipe':recipe,'seed':seed,'origin':origin,'data':data.fingerprint}
    if (out/'complete.json').exists():
        meta=a.read_json(out/'complete.json');assert meta['identity']==identity
        for name,h in meta['hashes'].items():assert a.sha(out/name)==h
        return
    assert not any(out.glob('panel*.pt')),'Incomplete bank cache requires recorded recovery'
    out.mkdir(parents=True,exist_ok=True);cfg=Config();records=[];hashes={}
    for panel in range(1 if recipe=='none' else PANELS+1):
        m,pairs=matrix(data.values[:origin],recipe,seed,origin,panel)
        view=data if panel==0 else augmented(data,origin,m)
        bank=a.Bank(view,origin,cfg,'cpu')
        payload={k:v for k,v in vars(bank).items() if k not in ['cfg','device']}
        # Recomputed panel scales are retained for audit, but the trainer uses
        # original panel0 scales for every loss to avoid an extra loss intervention.
        p=out/f'panel{panel}.pt';torch.save({'bank':payload,'mix_matrix':torch.tensor(m,dtype=torch.float32)},p)
        hashes[p.name]=a.sha(p)
        records.append({'panel':panel,'pairs':pairs,'mixed_columns':len(pairs)*2,
                        'matrix_sha256':hashlib.sha256(m.tobytes()).hexdigest()})
    a.write_json(out/'complete.json',{'identity':identity,'hashes':hashes,'panels':records})


def load_banks(cfg,origin,device):
    prepare_banks(cfg.recipe,cfg.seed,origin);out=bank_folder(cfg.recipe,cfg.seed,origin)
    banks=[];matrices=[]
    for panel in range(1 if cfg.recipe=='none' else PANELS+1):
        p=torch.load(out/f'panel{panel}.pt',map_location=device,weights_only=True)
        bank=a.Bank.__new__(a.Bank)
        for k,v in p['bank'].items():setattr(bank,k,v)
        bank.cfg=cfg;bank.device=device
        banks.append(bank);matrices.append(p['mix_matrix'])
    return banks,matrices


class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;self.network=a.Model(cfg)
    def forward(self,b):
        if 'mix_matrix' not in b:return self.network(b)
        embedding=b['mix_matrix']@self.network.embedding.weight
        # Original architecture and parameters; only the categorical embedding
        # is interpolated by the same original-data mixing matrix on this batch.
        return torch.func.functional_call(self.network,{'embedding.weight':embedding},(b,),strict=False)


def infer(model,bank):return a.infer(model,bank)


def sampler(seed,origin,count,windows):
    g=torch.Generator().manual_seed(seed*100000+origin)
    return torch.randint(count,(max(STEPS),windows),generator=g)


def dropout_rng(seed,origin,step,device):
    value=seed*10000000+origin*1000+step;torch.manual_seed(value)
    if device=='cuda':torch.cuda.manual_seed_all(value)


def folder(cfg,origin):return ROOT/f'runs/models/{cfg.name}/{cfg.seed}/{origin}'


class Ledger:
    def __enter__(self):
        self.path=ROOT/'runs/budget.json';self.state=a.read_json(self.path) if self.path.exists() else {'cap_seconds':3600,'charged_seconds':0.,'events':[]}
        assert 'active' not in self.state
        self.begin=time.perf_counter();self.state['active']={'epoch':time.time(),'pid':os.getpid()};a.write_json(self.path,self.state);return self
    def check(self):
        if self.state['charged_seconds']+time.perf_counter()-self.begin>self.state['cap_seconds']:raise RuntimeError('Registered stage budget reached')
    def __exit__(self,typ,value,tb):
        seconds=time.perf_counter()-self.begin;self.state['charged_seconds']+=seconds;self.state.pop('active')
        self.state['events'].append({'seconds':seconds,'complete':typ is None,'epoch':time.time()});a.write_json(self.path,self.state)


def train(cfg,origin,device='cuda'):
    validate()
    if origin not in DEV or cfg.seed!=42:
        frozen=a.read_json(ROOT/'runs/frozen.json');assert frozen['sources']==stamp() and frozen['candidates']
        assert any(c['config']['head']==cfg.head and (c['config']['recipe']==cfg.recipe or cfg.recipe=='none') for c in frozen['candidates'])
    a.runtime(cfg.seed);banks,matrices=load_banks(cfg,origin,device)
    # Initialization follows CPU cache preparation, so model RNG is reset again.
    a.runtime(cfg.seed);model=Model(cfg).to(device)
    initial_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    indices=sampler(cfg.seed,origin,len(banks[0].origins)-1,cfg.windows)
    identity={'sources':stamp(),'config':dataclasses.asdict(cfg),'origin':origin,'data':a.Data().fingerprint,
        'steps':STEPS,'initial_state_sha256':initial_hash,'sampler_sha256':hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
        'bank_manifest_sha256':a.sha(bank_folder(cfg.recipe,cfg.seed,origin)/'complete.json')}
    out=folder(cfg,origin)
    if (out/'complete.json').exists():assert a.read_json(out/'complete.json')['identity']==identity;return
    assert not any(out.glob('step*.pt')),'Do not overwrite interrupted training'
    out.mkdir(parents=True,exist_ok=True);optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
    records=[];losses=[]
    with Ledger() as ledger:
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        for step in range(1,max(STEPS)+1):
            ledger.check();panel=0 if cfg.recipe=='none' or step%2 else 1+((step//2-1)%PANELS)
            b=banks[panel].batch(indices[step-1].to(device))
            if panel:b['mix_matrix']=matrices[panel]
            model.train();dropout_rng(cfg.seed,origin,step,device)
            optimizer.zero_grad(set_to_none=True);loss=a.loss(model(b),b,cfg,banks[0].scales)
            assert torch.isfinite(loss);loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            losses.append(float(loss.detach()))
            if step in STEPS:
                pred=infer(model,banks[0]);assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
                np.save(out/f'prediction{step:04}.npy',pred)
                torch.save({'config':dataclasses.asdict(cfg),'state_dict':model.state_dict(),'identity':identity,'step':step},out/f'step{step:04}.pt')
                row={'steps':step,'loss_last100':float(np.mean(losses[-100:])),'last_grad_norm':float(norm),'seconds':time.perf_counter()-ledger.begin}
                records.append(row);print(json.dumps({'name':cfg.name,'seed':cfg.seed,'origin':origin,**row}),flush=True)
        a.write_json(out/'complete.json',{'identity':identity,'history':records,
            'parameters':sum(p.numel() for p in model.parameters()),'peak_cuda_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else 0,
            'environment':{'torch':str(torch.__version__),'numpy':np.__version__,'cuda':torch.version.cuda,
             'strict_deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
             'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,
             'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32}})
    del model,banks;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()


def verify():
    validate();a.runtime();data=a.Data();changed=a.Data();origin=720;changed.values[origin:]*=19
    cfg=Config(width=32,dropout=0.);reports=[]
    for recipe in RECIPES:
        m,pairs=matrix(data.values[:origin],recipe,42,origin,1)
        m2,_=matrix(changed.values[:origin],recipe,42,origin,1);np.testing.assert_array_equal(m,m2)
        view=augmented(data,origin,m);other=augmented(changed,origin,m2)
        bank=a.Bank(view,origin,cfg,'cpu');bank2=a.Bank(other,origin,cfg,'cpu')
        for k,v in bank.batch(torch.tensor([0,len(bank.origins)-2])).items():torch.testing.assert_close(v,bank2.batch(torch.tensor([0,len(bank.origins)-2]))[k],rtol=0,atol=0)
        # Each internal seasonal prototype uses strictly earlier dates, even
        # though fold-level normalizers and pairing were fitted on the prefix.
        for o in [288,origin-6,origin]:
            s=a.seasonal(view.values,o);short=a.seasonal(view.values[:o],o)
            np.testing.assert_array_equal(s,short);np.testing.assert_array_equal(s[0],s[288])
        a.runtime();model=Model(cfg);b=bank.batch(torch.tensor([0]));b['mix_matrix']=torch.tensor(m,dtype=torch.float32)
        model.train();out=model(b);value=a.loss(out,b,cfg,bank.scales);value.backward()
        assert torch.isfinite(value) and torch.isfinite(model.network.embedding.weight.grad).all()
        # The inherited final head is zero-initialized: the first backward
        # correctly cannot reach the embedding. Update that head once first.
        check_optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        check_optimizer.step();check_optimizer.zero_grad(set_to_none=True)
        second=a.loss(model(b),b,cfg,bank.scales);second.backward()
        assert torch.isfinite(second) and torch.isfinite(model.network.embedding.weight.grad).all()
        assert torch.any(model.network.embedding.weight.grad!=0)
        pred=infer(model,bank);np.testing.assert_array_equal(pred,infer(model,bank2))
        reports.append({'recipe':recipe,'mixed_columns':2*len(pairs),'positive_and_total_preserving':True,
            'prefix_invariant':True,'internal_seasonal_past_only':True,'lag289_safe':True,
            'embedding_mixture_backward_finite_nonzero':True,'loss':float(value.detach())})
    original=a.Bank(data,origin,cfg,'cpu');a.runtime();model=Model(cfg)
    reference=a.Model(cfg);reference.load_state_dict(model.network.state_dict());model.eval();reference.eval()
    batch=original.batch(predict=True)
    with torch.inference_mode():torch.testing.assert_close(model(batch)['point'],reference(batch)['point'],rtol=0,atol=0)
    # Tiny repeated-batch learning is a correctness check, never DEV selection.
    b=original.batch(torch.tensor([0]));opt=torch.optim.AdamW(model.parameters(),lr=.002)
    model.train();first=float(a.loss(model(b),b,cfg,original.scales).detach())
    for _ in range(60):
        opt.zero_grad();v=a.loss(model(b),b,cfg,original.scales);v.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    model.eval();last=float(a.loss(model(b),b,cfg,original.scales).detach());assert last<first*.85,(first,last)
    save=ROOT/'runs/cpu_verify.pt';torch.save(model.state_dict(),save);restored=Model(cfg);restored.load_state_dict(torch.load(save,weights_only=True))
    np.testing.assert_array_equal(infer(model,original),infer(restored,original))
    a.write_json(ROOT/'runs/cpu_verification.json',{'sources':stamp(),'device':'cpu','checks':reports,
        'identity_wrapper_equals_original_architecture':True,'small_batch_loss':[first,last],
        'fixed_weight_reload_exact':True,'no_dev_scoring_or_confirmation':True})
    print(json.dumps({'checks':len(reports),'loss':[first,last],'passed':True}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['verify','prepare','screen','train']);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--config',type=int,default=0);p.add_argument('--origin',type=int,default=720);p.add_argument('--seed',type=int,default=42);args=p.parse_args()
    if args.mode=='verify':verify()
    elif args.mode=='prepare':
        for recipe in RECIPES:
            for origin in DEV:prepare_banks(recipe,42,origin)
    elif args.mode=='screen':
        for cfg in configurations():
            for origin in DEV:train(cfg,origin,args.device)
    else:
        cfg=configurations()[args.config];cfg.seed=args.seed;train(cfg,args.origin,args.device)
