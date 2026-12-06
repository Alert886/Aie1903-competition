"""Prefix-only Chronos LoRA and matched native128/unrolled289 TimesFM LoRA.

The native128 control and unrolled289 arm share initial weights and sampled
windows. All autoregressive feedback is prediction, never future labels.
"""
from pathlib import Path
import os,sys,argparse,time,dataclasses,traceback,gc,inspect,textwrap,hashlib
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common import *
import torch

class ZeroSafeSqrt(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        result=torch.sqrt(x);ctx.save_for_backward(result);return result
    @staticmethod
    def backward(ctx,g):
        r,=ctx.saved_tensors;positive=r>0
        return torch.where(positive,g/torch.where(positive,2*r,torch.ones_like(r)),torch.zeros_like(g))

def repair_stats():
    from transformers.models.timesfm2_5 import modeling_timesfm2_5 as module
    cls=module.TimesFm2_5Model
    if getattr(cls,'_zero_safe_installed',False):return
    original=textwrap.dedent(inspect.getsource(cls._update_running_stats));replacement=original
    for var in ['inc_var','new_var']:
        old=f'torch.sqrt(torch.clamp({var}, min=0.0))';assert replacement.count(old)==1
        replacement=replacement.replace(old,f'ZeroSafeSqrt.apply(torch.clamp({var}, min=0.0))')
    namespace=dict(module.__dict__,ZeroSafeSqrt=ZeroSafeSqrt);exec(compile(replacement,'<forward-exact-zero-variance-gradient>','exec'),namespace)
    cls._update_running_stats=namespace['_update_running_stats'];cls._zero_safe_installed=True

def tfload(seed):
    from transformers import TimesFm2_5ModelForPrediction
    from peft import LoraConfig,get_peft_model
    repair_stats();torch.manual_seed(seed)
    m=TimesFm2_5ModelForPrediction.from_pretrained(ROOT/'models/timesfm25',local_files_only=True,dtype=torch.float32,attn_implementation='eager').cuda().eval()
    return get_peft_model(m,LoraConfig(r=4,lora_alpha=8,lora_dropout=0.,target_modules='all-linear',bias='none')).eval()

def rollout(m,x):
    h=x;points=[];quantiles=[]
    for length in [128,128,33]:
        p=m(past_values=list(h[:,-256:].unbind(0)),forecast_context_len=256,force_flip_invariance=True,truncate_negative=True)
        point=p.mean_predictions[:,:length];points.append(point);quantiles.append(p.full_predictions[:,:length,1:10]);h=torch.cat([h,point],1)
    return torch.cat(points,1),torch.cat(quantiles,1)

def tfinfer(m,values,o):
    out=[];m.eval()
    with torch.no_grad():
        for j in range(0,CELLS,16):
            x=torch.as_tensor(values[o-256:o,j:j+16].T.copy(),dtype=torch.float32,device='cuda');point,q=rollout(m,x);out.append(q.cpu().numpy())
    return np.concatenate(out).transpose(2,1,0).astype(np.float64)

def tftrain(o,mode,seed,steps):
    d=Data();values=d.values[:o].copy();dest=RUN/'experts/timesfm25_lora'/f'{mode}_s{seed}'/str(o);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    m=tfload(seed);params=[v for n,v in m.named_parameters() if v.requires_grad]
    assert all('lora_' in n for n,v in m.named_parameters() if v.requires_grad)
    starts=np.arange(256,o-289+1,32);assert len(starts)
    rng=np.random.default_rng(seed);cells=rng.integers(CELLS,size=(steps,8));cutoffs=rng.choice(starts,size=(steps,8))
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=.01);logs=[];tick=time.perf_counter()
    for s in range(steps):
        x=torch.as_tensor(np.stack([values[t-256:t,c] for t,c in zip(cutoffs[s],cells[s])]),dtype=torch.float32,device='cuda')
        y=torch.as_tensor(np.stack([values[t:t+289,c] for t,c in zip(cutoffs[s],cells[s])]),dtype=torch.float32,device='cuda')
        point,q=rollout(m,x);n=128 if mode=='native128' else 289;scale=x.std(1,correction=1).clamp_min(1.)[:,None]
        e=(point[:,:n]-y[:,:n])/scale;r=(y[:,:n,None]-q[:,:n])/scale[...,None]
        levels=torch.arange(1,10,device='cuda')[None,None,:]/10
        loss=e.square().mean()+torch.maximum(levels*r,(levels-1)*r).mean()
        opt.zero_grad();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        if s%20==0 or s+1==steps:logs.append(dict(step=s+1,loss=float(loss.detach())));print('TF_LORA',TRACK,mode,o,seed,logs[-1],flush=True)
    adapter={n:p.detach().cpu().clone() for n,p in m.state_dict().items() if 'lora_' in n};torch.save(adapter,dest/'adapter.pt')
    expected=tfinfer(m,values,o);del m,opt,params;gc.collect();torch.cuda.empty_cache();m=tfload(seed)
    result=m.load_state_dict(torch.load(dest/'adapter.pt',weights_only=True),strict=False);assert not result.unexpected_keys
    actual=tfinfer(m,values,o);np.testing.assert_array_equal(expected,actual);np.save(dest/'quantiles.npy',actual)
    meta=dict(quantiles=[.1,.2,.3,.4,.5,.6,.7,.8,.9],shape=list(actual.shape),mode=mode,seed=seed,steps=steps,seconds=time.perf_counter()-tick,logs=logs,reload_exact=True,target_max=int(cutoffs.max()+288),data=d.fingerprint,source_sha=sha(__file__))
    if o in DEV:meta['dev_scores']={str(v):evaluate(d,o,actual[k]) for k,v in enumerate(meta['quantiles'])}
    write(dest/'complete.json',meta)

def prepared(d,o,transform):
    raw=d.values[:o].copy();scale=np.maximum(raw.mean(0),1.)
    if transform=='asinh':raw=np.arcsinh(raw/scale)
    future=np.concatenate([np.full((1,289),np.nan),d.clock[o:o+289].T],axis=0).astype(np.float32)
    return [dict(context=torch.as_tensor(np.concatenate([raw[:,c:c+1],d.clock[:o]],1).T.copy(),dtype=torch.float32),future_covariates=torch.from_numpy(future.copy()),n_targets=1,n_covariates=2,n_future_covariates=2) for c in range(CELLS)],scale

def cpredict(m,inputs,scale,transform):
    q,_=m.predict_quantiles(inputs,prediction_length=289,quantile_levels=[.1,.2,.3,.4,.5,.6,.7,.8,.9],batch_size=96,context_length=576,cross_learning=False)
    out=np.concatenate([z.cpu().numpy() for z in q],axis=0).transpose(2,1,0).astype(np.float64)
    if transform=='asinh':out=np.sinh(out)*scale[None,None,:]
    assert np.isfinite(out).all();return np.maximum(out,0)

def ctrain(o,transform,seed,steps):
    from chronos import Chronos2Pipeline
    from transformers import TrainerCallback
    d=Data();dest=RUN/'experts/chronos_lora'/f'{transform}_s{seed}'/str(o);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    m=Chronos2Pipeline.from_pretrained('/root/aie1903_cell30_20261031/models/chronos-2',local_files_only=True,device_map='cuda')
    inputs,scale=prepared(d,o,transform);logs=[]
    class Record(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kwargs):
            if logs is not None:record=dict(step=state.global_step,**logs);globals()['write'](dest/'progress.json',record)
    tick=time.perf_counter()
    tuned=m.fit(inputs=inputs,prediction_length=289,finetune_mode='lora',lora_config=dict(r=8,lora_alpha=16,target_modules=['self_attention.q','self_attention.v','self_attention.k','self_attention.o','output_patch_embedding.output_layer']),context_length=576,min_past=144,learning_rate=1e-5,num_steps=steps,batch_size=8,output_dir=str(dest/'adapter'),seed=seed,data_seed=seed,report_to='none',disable_tqdm=True,logging_steps=20,callbacks=[Record()])
    tuned.model.eval();tuned.model=tuned.model.merge_and_unload();tuned.model.eval()
    p=cpredict(tuned,inputs,scale,transform);np.save(dest/'quantiles.npy',p)
    # Reload the official saved adapter path; merged numerical representation matches inference.
    reloaded=Chronos2Pipeline.from_pretrained(dest/'adapter/finetuned-ckpt',device_map='cuda',local_files_only=True);reloaded.model.eval()
    np.testing.assert_allclose(p,cpredict(reloaded,inputs,scale,transform),rtol=1e-6,atol=.1)
    meta=dict(quantiles=[.1,.2,.3,.4,.5,.6,.7,.8,.9],shape=list(p.shape),seed=seed,steps=steps,seconds=time.perf_counter()-tick,reload_close=True,data=d.fingerprint,source_sha=sha(__file__))
    if o in DEV:meta['dev_scores']={str(v):evaluate(d,o,p[k]) for k,v in enumerate(meta['quantiles'])}
    write(dest/'complete.json',meta)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('family',choices=['timesfm','chronos']);ap.add_argument('--origins',type=int,nargs='+',default=DEV);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--steps',type=int,default=100);args=ap.parse_args()
    torch.set_num_threads(4);torch.manual_seed(args.seed);np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for o in args.origins:
        for mode in (['native128','unroll289'] if args.family=='timesfm' else ['raw','asinh']):
            try:(tftrain if args.family=='timesfm' else ctrain)(o,mode,args.seed,args.steps)
            except Exception:
                target=RUN/'experts'/f'{args.family}_lora_failures'/f'{mode}_{o}_s{args.seed}.json';write(target,dict(error=traceback.format_exc()));print(traceback.format_exc(),flush=True)
            gc.collect();torch.cuda.empty_cache()
