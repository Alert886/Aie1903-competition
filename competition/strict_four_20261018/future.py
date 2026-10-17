"""Generate only frozen Sundial configs on later origins, in this new folder."""
from pathlib import Path
import sys,hashlib,time,argparse,json
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'foundation_sundial_20261018'))
import run_sundial as native
sys.path.insert(0,str(P/'sundial_decision_20261018'))
import decision
import numpy as np
c=native.c

def register():
    assert not (ROOT/'future_registration.json').exists()
    frozen=native.read(ROOT/'runs/frozen.json');assert frozen['selected']
    configs=sorted({r['structure'].split('_mape')[0].split('_five_risk')[0] for r in frozen['selected']})
    assert configs==['raw_c288']
    files=[Path(__file__),P/'sundial_decision_20261018/decision.py',P/'foundation_sundial_20261018/run_sundial.py',
           P/'foundation_sundial_20261018/deterministic_median.py',P/'foundation_sundial_20261018/protocol.json',
           P/'foundation_sundial_20261018/source_registration.json',ROOT/'protocol.json',ROOT/'runs/frozen.json']
    native.write(ROOT/'future_registration.json',dict(created_unix=time.time(),source_sha256={f.relative_to(P).as_posix():c.sha(f) for f in files},
        configs=configs,origins=[576,1152,1439,1728],seeds=[42,1903,2026],samples_per_seed=128,
        sampling='Reuse immutable original Sundial forward/RNG/batch128perseed/FP32/MATH; output here. Same raw_c288 config for both frozen point decisions. No seed selection.',
        decoding='Use bound original risk_decisions and normalizers; floor raw samples at1 before decoding. Same prefix-only scale. Future truth never input. No point/reweight changes.',
        before_confirmation_metrics=True,no_competition_submission=True))
    print('FUTURE_REGISTERED',c.sha(ROOT/'future_registration.json'),flush=True)

def run():
    import torch
    reg=native.read(ROOT/'future_registration.json')
    for f,h in reg['source_sha256'].items():assert c.sha(P/f)==h,f
    protocol,_=native.guard(True)
    data=c.Data();model=native.model_load('cuda');checks=[]
    cfg={'name':'raw_c288','transform':'raw','context':288}
    selected=native.read(ROOT/'runs/frozen.json')['selected']
    needed={r['structure'].removeprefix('raw_c288_') for r in selected}
    for o in reg['origins']:
        x=native.inputs(data.values,o,cfg)
        changed=data.values.copy();changed[o:]=changed[o:]*3+123
        x2=native.inputs(changed,o,cfg);assert np.array_equal(x,x2)
        draws=[]
        for seed in reg['seeds']:
            path=ROOT/'runs/samples/raw_c288'/str(o)/f'seed{seed}.npy'
            if path.exists():
                meta=native.read(path.with_suffix('.json'))
                assert meta['sha256']==c.sha(path) and meta['future_registration_sha256']==c.sha(ROOT/'future_registration.json')
                raw=np.load(path,allow_pickle=False)
            else:
                raw,stats=native.forward(model,x,seed,o,protocol)
                path.parent.mkdir(parents=True,exist_ok=True);np.save(path,raw)
                native.write(path.with_suffix('.json'),dict(origin=o,seed=seed,config=cfg,sha256=c.sha(path),
                    input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),future_registration_sha256=c.sha(ROOT/'future_registration.json'),**stats))
            if seed==42:
                repeat,_=native.forward(model,x2,seed,o,protocol)
                assert np.array_equal(raw,repeat)
                checks.append(dict(origin=o,prefix_mutation_max_error=float(abs(raw-repeat).max()),step289_max_error=float(abs(raw[:,:,-1]-repeat[:,:,-1]).max())))
            draws.append(np.maximum(raw.astype(float),1))
            print('FUTURE_SAMPLES',o,seed,flush=True)
        norm=decision.normalizers(data.values[:o]);assert norm==decision.normalizers(changed[:o])
        sample=np.concatenate(draws,axis=1).transpose(2,0,1).reshape(-1,384)/1e6
        predictions,diagnostics=decision.risk_decisions(sample,norm)
        for name in sorted(needed):
            pred=predictions[name].reshape(289,217)*1e6
            path=ROOT/'runs/forecasts'/f'raw_c288_{name}'/f'{o}.npy'
            assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);np.save(path,pred)
            native.write(path.with_suffix('.json'),dict(origin=o,config='raw_c288',decision=name,sha256=c.sha(path),
                protocol_sha256=c.sha(ROOT/'protocol.json'),future_registration_sha256=c.sha(ROOT/'future_registration.json'),
                prefix_mutation=True,normalizers=norm,diagnostics=diagnostics))
    del model;torch.cuda.empty_cache();model=native.model_load('cuda')
    x=native.inputs(data.values,576,cfg);repeat,_=native.forward(model,x,42,576,protocol)
    assert np.array_equal(repeat,np.load(ROOT/'runs/samples/raw_c288/576/seed42.npy',allow_pickle=False))
    del model;torch.cuda.empty_cache()
    native.write(ROOT/'runs/future_verification.json',dict(passed=True,checks=checks,reload_max_error=0,
        future_registration_sha256=c.sha(ROOT/'future_registration.json'),CONF_scored=False,GPU_released=True))
    print('FROZEN_FUTURE_GENERATION_PASS',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','run']);a=ap.parse_args();globals()[a.command]()
