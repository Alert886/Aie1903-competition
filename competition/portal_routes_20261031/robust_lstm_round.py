"""Strict-runtime matched controls, SAM, and training-window risk regularization.

Randomly initialized pure LSTMs. No pretrained predictions or portal scores enter
training. Stored forecasts are fused separately with a fixed small weight.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,copy,dataclasses,gc,time
import torch
import pure_routes as pure
import scratch_core as core
from strict_replay_probe import install_deterministic_interpolation
from common import *

ORIGINS=[576,720,864,1008,1152,1439,1728]
ARMS=['control','sam','window_risk']
OUT=RUN/'robust_lstm_20261101'

def setup():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    install_deterministic_interpolation()

def loss(model,b,cfg,bank,arm):
    out=model(b);original=pure.objective(out,b,cfg,bank)
    if arm!='window_risk':return original
    n=len(b['x']);values=[]
    for j in range(n):
        cut=lambda v:v[j:j+1] if torch.is_tensor(v) and v.ndim and v.shape[0]==n else v
        values.append(pure.objective({k:cut(v) for k,v in out.items()},{k:cut(v) for k,v in b.items()},cfg,bank))
    values=torch.stack(values)
    return original+.25*torch.sqrt(values.var(unbiased=False)+1e-8)

def train(arm,o,seed):
    folder=OUT/arm/f's{seed}'/str(o);folder.mkdir(parents=True,exist_ok=True)
    identity=dict(registration=sha(OUT/'registration.json'),origin=o,seed=seed,arm=arm)
    if (folder/'complete.json').exists():assert read(folder/'complete.json')['identity']==identity;return
    cfg=next(c for c in pure.configurations() if c.name==('refine_smooth_1.0' if TRACK=='cell30' else 'sqrt_balanced'))
    cfg=dataclasses.replace(cfg,name=arm,seed=seed)
    core.runtime(seed);bank,model=pure.make(cfg,Data(),o)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
    rows=[];tick=time.perf_counter()
    for step in range(1,501):
        model.train();batch=bank.batch(torch.randint(len(bank.origins)-1,(cfg.windows,),device='cuda'))
        opt.zero_grad(set_to_none=True)
        cpu_state=torch.random.get_rng_state();gpu_state=torch.cuda.get_rng_state()
        value=loss(model,batch,cfg,bank,arm);assert torch.isfinite(value);value.backward()
        if arm=='sam':
            parameters=[p for p in model.parameters() if p.grad is not None]
            norm=torch.sqrt(sum(p.grad.square().sum() for p in parameters)).clamp_min(1e-12)
            saved=[p.detach().clone() for p in parameters]
            with torch.no_grad():
                for p in parameters:p.add_(.02*p.grad/norm)
            opt.zero_grad(set_to_none=True)
            # Reuse dropout masks so the perturbation probes the same objective.
            torch.random.set_rng_state(cpu_state);torch.cuda.set_rng_state(gpu_state)
            perturbed=loss(model,batch,cfg,bank,arm);assert torch.isfinite(perturbed);perturbed.backward()
            with torch.no_grad():
                for p,old in zip(parameters,saved):p.copy_(old)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step not in [250,500]:continue
        prediction=pure.prediction(model,bank,cfg)
        np.save(folder/f'prediction{step}.npy',prediction)
        torch.save(dict(state_dict=model.state_dict(),config=dataclasses.asdict(cfg),origin=o,step=step),folder/f'step{step}.pt')
        # Use a newly constructed module to verify checkpoint restoration.
        diagnostic_cpu=torch.random.get_rng_state();diagnostic_gpu=torch.cuda.get_rng_state()
        _,fresh=pure.make(cfg,Data(),o);fresh.load_state_dict(torch.load(folder/f'step{step}.pt',weights_only=True)['state_dict'])
        np.testing.assert_array_equal(prediction,pure.prediction(fresh,bank,cfg));del fresh
        torch.random.set_rng_state(diagnostic_cpu);torch.cuda.set_rng_state(diagnostic_gpu)
        row=dict(step=step,training_batch_loss=float(value.detach()),seconds=time.perf_counter()-tick,
            scores=evaluate(Data(),o,prediction) if o<1728 else None)
        rows.append(row);print('ROBUST_LSTM',TRACK,arm,seed,o,step,row['seconds'],flush=True)
    write(folder/'complete.json',dict(identity=identity,history=rows,reload_exact=True))
    del model,bank,opt;gc.collect();torch.cuda.empty_cache()

def analyze(seeds):
    d=Data();rows=[]
    for arm in ARMS:
        for step in [250,500]:
            pure_scores=[];control_scores=[];fusion_scores=[];references=[]
            folder=OUT/'ensemble'/f'{arm}_{step}';folder.mkdir(parents=True,exist_ok=True)
            for o in ORIGINS:
                p=np.mean([np.load(OUT/arm/f's{s}'/str(o)/f'prediction{step}.npy') for s in seeds],axis=0)
                c=np.mean([np.load(OUT/'control'/f's{s}'/str(o)/'prediction500.npy') for s in seeds],axis=0)
                b=np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy')
                fused=b+.1*np.clip(p-b,-.25*b,.25*b)
                np.save(folder/f'pure_{o}.npy',p);np.save(folder/f'prediction_{o}.npy',fused)
                if o<1728:
                    pure_scores.append(evaluate(d,o,p));control_scores.append(evaluate(d,o,c))
                    fusion_scores.append(evaluate(d,o,fused));references.append(evaluate(d,o,b))
            pure_result=compare(pure_scores,control_scores);result=compare(fusion_scores,references)
            replay=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
            valid=qualifies(result,6)
            row=dict(arm=arm,step=step,seeds=seeds,pure_vs_strict_control=pure_result,fusion_vs_latest=result,
                qualifies_vs_rebuilt=valid,reference_reproduced=replay,qualifies_historical=valid and replay)
            if valid:csv(d,fused,folder/f'{TRACK}_{arm}_{step}_research.csv')
            rows.append(row);print('ROBUST_RESULT',TRACK,arm,step,pure_result,result,flush=True)
    write(OUT/'result.json',dict(rows=rows,warning='Exposed historical intervals; no official accuracy claim.'))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seeds',nargs='+',type=int,default=[42,1903]);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    registration=dict(arms=ARMS,origins=ORIGINS,steps=[250,500],seeds=args.seeds,
        sam_rho=.02,window_risk=.25,weight_decay=.01,exposed_history=True,pretrained=False,
        sources={p.name:sha(p) for p in [ROOT/'robust_lstm_round.py',ROOT/'strict_replay_probe.py',ROOT/'pure_routes.py',ROOT/'scratch_core.py']},data=Data().fingerprint)
    path=OUT/'registration.json'
    if path.exists():assert read(path)==registration
    else:write(path,registration)
    setup()
    for arm in ARMS:
        for seed in args.seeds:
            for o in ORIGINS:train(arm,o,seed)
    analyze(args.seeds)

if __name__=='__main__':main()
