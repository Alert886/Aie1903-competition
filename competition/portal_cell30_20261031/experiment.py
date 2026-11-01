"""Cell 30 migration: prefix-only scratch training and frozen fusion selection."""
import argparse, dataclasses, gc, itertools, platform, time
import numpy as np
import torch
from common import *
from scratch import Config, Bank, Model, loss, infer, runtime, seasonal

RUN=ROOT/'runs'
SEEDS=[42,1903,2026]
STEPS=[100,250,500]

def configs():
    base=Config(name='normal_peer',head='normal',peers=True,prior=.5)
    return [base,dataclasses.replace(base,name='point_peer',head='point'),
            dataclasses.replace(base,name='mq_peer',head='mq'),
            dataclasses.replace(base,name='normal_independent',peers=False),
            dataclasses.replace(base,name='normal_small',width=64),
            dataclasses.replace(base,name='normal_short',lookback=144)]

def register():
    RUN.mkdir(exist_ok=True)
    p={'data':Data().fingerprint,'development':DEV,'confirmation':CHECK,
       'final':FINAL,'seeds':SEEDS,'screen_checkpoints':STEPS,
       'configs':[dataclasses.asdict(c) for c in configs()],
       'selection':'three DEV folds only; best two recipes repeat 3 seeds, then freeze; do not tune on CHECK',
       'holdout':'1439 has no target overlap with DEV; other diagnostics and six-fold scores are correlated',
       'adaptation':'old multiscale patch LSTM, instance normalization, historical peers, season anchor, normal/mq heads; no old weights',
       'source':{f.name:sha(f) for f in ROOT.glob('*.py')}}
    path=RUN/'protocol.json'
    if path.exists():
        assert read_json(path)==p,'Protocol/source changed after registration'
    else:write_json(path,p)
    write_json(RUN/'environment.json',dict(python=platform.python_version(),torch=str(torch.__version__),
               numpy=np.__version__,pandas=pd.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()))

def path(cfg,origin):return RUN/f'models/{cfg.name}/s{cfg.seed}/{origin}'

def train(cfg,origin,steps):
    folder=path(cfg,origin);folder.mkdir(parents=True,exist_ok=True)
    done=folder/'complete.json'
    identity=dict(config=dataclasses.asdict(cfg),origin=origin,steps=steps,data=Data().fingerprint)
    if done.exists():
        assert read_json(done)['identity']==identity
        return
    runtime(cfg.seed);bank=Bank(Data(),origin,cfg,'cuda');model=Model(cfg).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
    start=time.perf_counter();history=[];values=[];torch.cuda.reset_peak_memory_stats()
    for step in range(1,max(steps)+1):
        model.train();b=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
        opt.zero_grad(set_to_none=True);v=loss(model(b),b,cfg,bank.scales)
        assert torch.isfinite(v);v.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();values.append(float(v.detach()))
        if step in steps:
            pred=infer(model,bank);assert pred.shape==(289,30) and np.isfinite(pred).all()
            np.save(folder/f'prediction{step}.npy',pred)
            torch.save({'config':dataclasses.asdict(cfg),'state_dict':model.state_dict(),'origin':origin,'step':step},folder/f'step{step}.pt')
            row=dict(step=step,loss=float(np.mean(values[-100:])),seconds=time.perf_counter()-start)
            history.append(row);print('TRAIN',cfg.name,cfg.seed,origin,row,flush=True)
    # Restore with a fresh module: a real checkpoint validation, not cache replay.
    restored=Model(cfg).cuda();restored.load_state_dict(torch.load(folder/f'step{max(steps)}.pt',weights_only=True)['state_dict'])
    np.testing.assert_array_equal(pred,infer(restored,bank))
    write_json(done,dict(identity=identity,history=history,parameters=sum(p.numel() for p in model.parameters()),
                        reload_exact=True,peak_memory_bytes=torch.cuda.max_memory_allocated()))
    del bank,model,opt,restored;gc.collect();torch.cuda.empty_cache()

def verify():
    register();runtime();data=Data();cfg=configs()[0];cfg.width=64
    bank=Bank(data,720,cfg,'cuda');changed=Data();changed.values[720:]*=99
    other=Bank(changed,720,cfg,'cuda')
    for key in ['z','raw','enc','mu','sd','base','globalstats','hw']:
        assert torch.equal(getattr(bank,key),getattr(other,key)),key
    model=Model(cfg).cuda();np.testing.assert_array_equal(infer(model,bank),infer(model,other))
    b=bank.batch(torch.tensor([0],device='cuda'));model.eval()
    first=float(loss(model(b),b,cfg,bank.scales).detach());opt=torch.optim.AdamW(model.parameters(),lr=.002)
    model.train()
    for _ in range(100):
        opt.zero_grad();v=loss(model(b),b,cfg,bank.scales);v.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    model.eval()
    last=float(loss(model(b),b,cfg,bank.scales).detach());assert last<first*.9,(first,last)
    np.testing.assert_array_equal(seasonal(data.values,720)[0],seasonal(data.values,720)[288])
    # Compare pooling against direct NumPy equations with values spanning both masks.
    y=np.array([[2e5,4e5,2e6],[1e6,5e5,3e6]]);p=y*np.array([[.8,1.1,.9],[1.2,.7,1.05]])
    m=metrics(y,p);e=np.abs(p-y)
    expected=[e.mean(),np.sqrt((e**2).mean()),100*(e/y).mean(),100*(e[y>=3e5]/y[y>=3e5]).mean(),100*(e[y>=1e6]/y[y>=1e6]).mean()]
    np.testing.assert_allclose([m[k] for k in KEYS],expected,rtol=1e-12)
    write_json(RUN/'checks.json',dict(prefix_invariance=True,lag289=True,metric_equations=True,overfit_first=first,overfit_last=last))
    print('CHECKS_PASSED',first,last,flush=True)

def screen():
    assert (RUN/'checks.json').exists()
    for cfg in configs():
        for origin in DEV:train(cfg,origin,STEPS)
    data=Data();refs=[score(data,o,seasonal(data.values,o)) for o in DEV];rows=[]
    for cfg in configs():
        for step in STEPS:
            scores=[score(data,o,np.load(path(cfg,o)/f'prediction{step}.npy')) for o in DEV]
            rows.append(dict(name=cfg.name,step=step,scores=scores,**relative(scores,refs)))
    rows.sort(key=lambda r:-r['gain_percent'])
    finalists=[]
    for r in rows:
        if r['name'] not in [x['name'] for x in finalists]:finalists.append(r)
        if len(finalists)==2:break
    write_json(RUN/'screen.json',{'ranking':rows,'finalists':finalists})
    for r in finalists:
        for seed in SEEDS[1:]:
            cfg=dataclasses.replace(next(c for c in configs() if c.name==r['name']),seed=seed)
            for origin in DEV:train(cfg,origin,[r['step']])
    choices=[]
    for r in finalists:
        scores=[score(data,o,pure(r,o)) for o in DEV]
        choices.append(dict(name=r['name'],step=r['step'],scores=scores,**relative(scores,refs)))
    winner=max(choices,key=lambda r:r['gain_percent'])
    write_json(RUN/'pure_selection.json',{'winner':winner,'choices':choices})
    print('PURE_SELECTED',winner['name'],winner['step'],winner['gain_percent'],flush=True)

def pure(choice,origin):
    return np.mean([np.load(RUN/f"models/{choice['name']}/s{s}/{origin}/prediction{choice['step']}.npy") for s in SEEDS],axis=0)

def ext(name,origin):return np.load(RUN/f'external/{name}_{origin}.npy')

def calibrated(data,origin):
    raw=lambda o:.5*(ext('chronos',o)+ext('timesfm',o))
    errors={}
    for past in [288,576,864,1152]:
        if past>=origin:continue
        pred=raw(past)
        for h in range(289):
            t=past+h
            if t<origin:errors[t]=np.log(data.values[t])-np.log(np.maximum(pred[h],1))
    adjustment=np.zeros(288)
    for slot in range(288):
        chunks=[v for t,v in errors.items() if t%288==slot]
        if chunks:adjustment[slot]=.5*np.median(np.concatenate(chunks))
    return raw(origin)*np.exp(adjustment[np.arange(origin,origin+289)%288])[:,None]

def blend(base,p,season,recipe):
    mix=(1-recipe['lstm'])*base+recipe['lstm']*p
    return recipe['calibration']*np.expm1((1-recipe['season'])*np.log1p(mix)+recipe['season']*np.log1p(season))

def freeze():
    data=Data();choice=read_json(RUN/'pure_selection.json')['winner']
    sources={'raw':{o:.5*(ext('chronos',o)+ext('timesfm',o)) for o in DEV},
             'clock':{o:calibrated(data,o) for o in DEV}}
    # Select foundation reference on DEV only, then judge added LSTM against it.
    seasonal_ref=[score(data,o,seasonal(data.values,o)) for o in DEV]
    base_name=max(sources,key=lambda n:relative([score(data,o,sources[n][o]) for o in DEV],seasonal_ref)['gain_percent'])
    refs=[score(data,o,sources[base_name][o]) for o in DEV]
    rows=[]
    for alpha,s,cal in itertools.product([.1,.25,.5,.75,1.],[0.,.05,.1],[.995,1.,1.005]):
        recipe={'lstm':alpha,'season':s,'calibration':cal}
        scores=[score(data,o,blend(sources[base_name][o],pure(choice,o),seasonal(data.values,o),recipe)) for o in DEV]
        row=dict(recipe=recipe,scores=scores,**relative(scores,refs));rows.append(row)
    eligible=[r for r in rows if r['gain_percent']>0 and r['metric_wins']>=4 and r['fold_wins']>=2 and r['worst_metric_regression_percent']<=2]
    best=max(eligible or rows,key=lambda r:r['gain_percent'])
    frozen=dict(pure=choice,foundation=base_name,fusion=best,qualified_on_dev=bool(eligible),
                declaration='Frozen before confirmation. If confirmation fails report honestly; no refitting against it.',
                protocol_sha256=sha(RUN/'protocol.json'))
    write_json(RUN/'fusion_search.json',rows);write_json(RUN/'frozen.json',frozen)
    print('FROZEN',frozen,flush=True)

def finalize():
    frozen=read_json(RUN/'frozen.json');data=Data();choice=frozen['pure']
    for seed in SEEDS:
        cfg=dataclasses.replace(next(c for c in configs() if c.name==choice['name']),seed=seed)
        for origin in CHECK+[FINAL]:train(cfg,origin,[choice['step']])
    scores={};predictions={}
    for o in sorted(set(DEV+CHECK+[FINAL])):
        pp=pure(choice,o);base=calibrated(data,o) if frozen['foundation']=='clock' else .5*(ext('chronos',o)+ext('timesfm',o))
        predictions[o]={'seasonal':seasonal(data.values,o),'lstm':pp,'foundation':base,
                        'fusion':blend(base,pp,seasonal(data.values,o),frozen['fusion']['recipe'])}
        for name,pred in predictions[o].items():
            (RUN/'predictions').mkdir(exist_ok=True);np.save(RUN/f'predictions/{name}_{o}.npy',pred)
        if o<FINAL:scores[str(o)]={k:score(data,o,p) for k,p in predictions[o].items()}
    result={'scores':scores,'frozen':frozen,'comparisons':{}}
    for phase,origins in [('development',DEV),('confirmation',CHECK),('final_holdout',[1439]),('all_six',sorted(DEV+CHECK))]:
        refs=[scores[str(o)]['foundation'] for o in origins]
        result['comparisons'][phase]={n:relative([scores[str(o)][n] for o in origins],refs) for n in ['lstm','fusion']}
    q=result['comparisons']['confirmation']['fusion']
    result['qualified_confirmation']=q['gain_percent']>0 and q['metric_wins']>=4 and q['fold_wins']>=2 and q['worst_metric_regression_percent']<=2
    for name in ['lstm','foundation','fusion']:export_csv(data,predictions[FINAL][name],RUN/f'{name}_candidate.csv')
    write_json(RUN/'result.json',result)
    print('COMPLETE',result['comparisons'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=['verify','screen','freeze','finalize']);args=a.parse_args()
    {'verify':verify,'screen':screen,'freeze':freeze,'finalize':finalize}[args.command]()
