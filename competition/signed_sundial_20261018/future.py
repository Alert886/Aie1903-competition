"""Frozen Sundial native inference only; writes here, never modifies original experiment."""
from pathlib import Path
import sys,time,json,argparse,hashlib,shutil
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'foundation_sundial_20261018'));import run_sundial as native
import numpy as np
c=native.c
def register():
    assert not (ROOT/'future_registration.json').exists();f=native.read(ROOT/'runs/frozen.json');assert f['selected']
    configs=sorted({r['structure'].rsplit('_',1)[0] for r in f['selected']});assert configs==['log1p_c576']
    paths=[Path(__file__),ROOT/'runs/frozen.json',ROOT/'protocol.json',ROOT/'source_registration.json',ROOT/'selection_addendum.json',P/'foundation_sundial_20261018/run_sundial.py',P/'foundation_sundial_20261018/deterministic_median.py',P/'foundation_sundial_20261018/protocol.json',P/'foundation_sundial_20261018/source_registration.json']
    native.write(ROOT/'future_registration.json',dict(created_unix=time.time(),configs=configs,origins=c.CONF+[1728],seeds=[42,1903,2026],samples_per_seed=128,source_sha256={p.relative_to(P).as_posix():c.sha(p) for p in paths},
        decoding='Original384draws: log1p expm1(float64) perdraw, fail overflow/nonfinite, then floor0 and concatenate before NumPy median. Never usefloor1riskdecoding. Also save eachseedpoint asdiagnostic.',
        CONF_not_scored=True,GPU_requires_handover_from_pure=True))
    print('FUTURE_REGISTERED',c.sha(ROOT/'future_registration.json'),flush=True)
def run():
    import torch,gc
    r=native.read(ROOT/'future_registration.json')
    for p,h in r['source_sha256'].items():assert c.sha(P/p)==h,p
    p,_=native.guard(True);f=native.read(ROOT/'runs/frozen.json');data=c.Data();cfg={'name':'log1p_c576','context':576,'transform':'log1p'}
    decisions=sorted({x['structure'].rsplit('_',1)[1] for x in f['selected']});assert decisions==['median'];native.settings();model=native.model_load('cuda');checks=[]
    for o in r['origins']:
        x=native.inputs(data.values,o,cfg);changed=data.values.copy();changed[o:]=1e12;x2=native.inputs(changed,o,cfg);assert np.array_equal(x,x2);draws=[];records=[]
        for seed in r['seeds']:
            path=ROOT/'runs/samples'/cfg['name']/str(o)/f'seed{seed}.npy';assert not path.exists();raw,stats=native.forward(model,x,seed,o,p)
            path.parent.mkdir(parents=True,exist_ok=True);np.save(path,raw)
            meta=dict(origin=o,config=cfg,seed=seed,sha256=c.sha(path),input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),batch_rng_seeds=[native.seed_for(seed,o,start) for start in range(0,217,8)],future_registration_sha256=c.sha(ROOT/'future_registration.json'),native_protocol_sha256=c.sha(P/'foundation_sundial_20261018/protocol.json'),native_source_registration_sha256=c.sha(P/'foundation_sundial_20261018/source_registration.json'),**stats)
            native.write(path.with_suffix('.json'),meta);records.append(dict(path=path.relative_to(P).as_posix(),sha256=c.sha(path),metadata_sha256=c.sha(path.with_suffix('.json'))))
            if seed==42:
                again,_=native.forward(model,x2,seed,o,p);assert np.array_equal(raw,again);checks.append(dict(origin=o,prefix_mutation_max_error=float(abs(raw-again).max()),step289_max_error=float(abs(raw[:,:,-1]-again[:,:,-1]).max())))
            restored=native.physical(raw,'log1p');draws.append(restored)
            single=np.median(restored,axis=1).T;singlepath=ROOT/'runs/forecasts'/f"{cfg['name']}_median_seed{seed}"/f'{o}.npy';singlepath.parent.mkdir(parents=True,exist_ok=True);np.save(singlepath,single)
            print('SAMPLES',o,seed,stats['inference_seconds'],flush=True)
        pooled=np.concatenate(draws,axis=1);assert pooled.shape==(217,384,289);q=np.median(pooled,axis=1).T;path=ROOT/'runs/forecasts'/f"{cfg['name']}_median"/f'{o}.npy';assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);np.save(path,q)
        native.write(path.with_suffix('.json'),dict(origin=o,config=cfg,decision='median',sha256=c.sha(path),input_records=records,protocol_sha256=c.sha(ROOT/'protocol.json'),frozen_sha256=c.sha(ROOT/'runs/frozen.json'),future_registration_sha256=c.sha(ROOT/'future_registration.json'),pooled_samples=384,per_draw_projection='floor0_after_float64_expm1',prefix_only=True))
    del model;gc.collect();torch.cuda.empty_cache();model=native.model_load('cuda');x=native.inputs(data.values,576,cfg);again,_=native.forward(model,x,42,576,p);old=np.load(ROOT/'runs/samples/log1p_c576/576/seed42.npy',allow_pickle=False);assert np.array_equal(old,again);del model;torch.cuda.empty_cache()
    # Selected DEV points are copied verbatim only for portable confirmation input binding.
    for structure in {x['structure'] for x in f['selected']}:
        for o in c.DEV:
            old=P/'foundation_sundial_20261018/runs/forecasts'/structure/f'{o}.npy';new=ROOT/'runs/forecasts'/structure/f'{o}.npy';assert not new.exists();shutil.copy2(old,new);shutil.copy2(old.with_suffix('.json'),new.with_suffix('.json'))
            for seed in r['seeds']:
                src=P/'foundation_sundial_20261018/runs/forecasts'/f'{structure}_seed{seed}'/f'{o}.npy';dest=ROOT/'runs/forecasts'/f'{structure}_seed{seed}'/f'{o}.npy';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
    native.write(ROOT/'runs/future_verification.json',dict(passed=True,checks=checks,reload_max_error=0,future_registration_sha256=c.sha(ROOT/'future_registration.json'),CONF_scored=False))
    print('FROZEN_FUTURE_PASS',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','run']);a=ap.parse_args();globals()[a.command]()
