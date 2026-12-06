"""Native fixed-checkpoint experts, adapted from the archived 217-cell experiments.

Only prefix inputs. Outputs [quantile,horizon,series]; scoring is DEV-only.
Environment selection and original model revision are recorded separately.
"""
from pathlib import Path
import argparse,sys,os,json,time,gc,traceback,importlib.metadata as md
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','4')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common import Data,DEV,CELLS,TRACK,RUN,write,read,sha,evaluate
import numpy as np
import torch

def settings():
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False

def configs(name):
    transforms=['raw','log1p'] if name in ['sundial','timemoe50','timemoe200'] else ['raw','asinh']
    groups=['uni','joint'] if name in ['toto22m','toto1b','toto25b','tirex2','t0','t0beta'] else ['uni']
    contexts=[288,576,1152] if name in ['toto22m','toto1b','toto25b','granite','moirai'] else [288,576]
    rows=[dict(name=f'{t}_{g}_c{n}',transform=t,group=g,context=n,calendar=False) for t in transforms for g in groups for n in contexts]
    if name in ['tirex2','t0','t0beta']:
        rows += [dict(name=f'raw_{g}_c576_clock',transform='raw',group=g,context=576,calendar=True) for g in groups]
    return rows

def inputs(values,origin,cfg,name):
    past=np.array(values[:origin],dtype=np.float64,copy=True)
    scale=np.maximum(past.mean(0),1.)
    x=past[-cfg['context']:]
    if name.startswith('toto'):x=x[-(len(x)//32)*32:]
    if cfg['transform']=='asinh':x=np.arcsinh(x/scale)
    elif cfg['transform']=='log1p':x=np.log1p(x)
    return np.ascontiguousarray(x.T,dtype=np.float32),scale

def inverse(raw,scale,transform):
    # Inverse transforms on each native quantile/sample, before point decisions.
    x=np.asarray(raw,dtype=np.float64)
    with np.errstate(over='raise',invalid='raise'):
        if transform=='asinh':x=np.sinh(x)*scale[None,None,:]
        elif transform=='log1p':x=np.expm1(x)
    assert np.isfinite(x).all(), 'Nonfinite inverse; this route fails without upper clipping.'
    return np.maximum(x,0)

def load(name):
    path=ROOT/'models'/name
    if name.startswith('toto'):
        from toto2 import Toto2Model
        return Toto2Model.from_pretrained(path,local_files_only=True,token=False).cuda().eval()
    if name=='tirex2':
        from tirex2 import load_model
        m=load_model(path,device='cuda',use_flex_attention=False,compile=False)
        from tirex2.model.component.flashrnn_slstm import _FlashRNNLayer
        for layer in m.model.modules():
            if isinstance(layer,_FlashRNNLayer):layer.config.backend='vanilla';layer.config.__post_init__();layer.config._flashrnn_config=None
        return m
    if name=='granite':
        from tsfm_public.models.patchtst_fm import PatchTSTFMForPrediction
        return PatchTSTFMForPrediction.from_pretrained(path,local_files_only=True).cuda().eval()
    if name=='moirai':
        sys.path.insert(0,str(ROOT/'experts/vendor/moirai/src'))
        from uni2ts.model.moirai2 import Moirai2Module
        from safetensors.torch import load_model
        m=Moirai2Module(**read(path/'config.json'));load_model(m,str(path/'model.safetensors'),strict=True)
        return m.cuda().eval()
    if name in ['sundial','timemoe50','timemoe200']:
        from transformers import AutoModelForCausalLM
        kwargs={} if name=='sundial' else {'torch_dtype':torch.float32,'attn_implementation':'eager'}
        return AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=True,use_safetensors=True,**kwargs).cuda().eval()
    if name in ['t0','t0beta']:
        from t0 import T0Forecaster
        return T0Forecaster.from_pretrained(path,local_files_only=True,token=False).cuda().eval()
    if name=='timesfm25':
        from transformers import TimesFm2_5ModelForPrediction
        return TimesFm2_5ModelForPrediction.from_pretrained(path,local_files_only=True).cuda().eval()
    raise ValueError(name)

def forward(model,name,x,cfg,calendar,horizon=289,seed=42,samples=128):
    c=len(x);chunks=[];quantiles=np.arange(1,10)/10
    # Standard math attention avoids platform-dependent fused reductions.
    with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        if name.startswith('toto'):
            size=c if cfg['group']=='joint' else 8
            for j in range(0,c,size):
                target=torch.as_tensor(x[j:j+size][None] if cfg['group']=='joint' else x[j:j+size,None],device='cuda')
                p=model.forecast(dict(target=target,target_mask=torch.ones_like(target,dtype=torch.bool),series_ids=torch.zeros(target.shape[:2],dtype=torch.long,device='cuda')),horizon=horizon,decode_block_size=None,has_missing_values=False)
                chunks.append(p.float().cpu().numpy().transpose(1,2,0,3).reshape(-1,9,horizon))
        elif name=='tirex2':
            from tirex2 import TimeseriesType
            size=c if cfg['group']=='joint' else 1
            future=None if not cfg['calendar'] else torch.from_numpy(calendar)
            tasks=[TimeseriesType(target=torch.from_numpy(x[j:j+size]),past_covariates=None,future_covariates=future) for j in range(0,c,size)]
            raw=model.forecast(tasks,prediction_length=horizon,output_type='numpy',batch_size=16,tta_sign_flip=False,tta_diff=False)
            chunks=[np.asarray(z) for z in raw];quantiles=np.asarray(model.quantiles.detach().cpu() if hasattr(model.quantiles,'detach') else model.quantiles)
        elif name=='granite':
            for j in range(0,c,4):
                target=torch.as_tensor(x[j:j+4,:,None],device='cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    p=model(past_values=target,prediction_length=horizon,quantile_levels=list(quantiles),return_dict=True)
                chunks.append(p.quantile_outputs[...,0].float().cpu().numpy())
        elif name=='moirai':
            from uni2ts.model.moirai2 import Moirai2Forecast
            m=Moirai2Forecast(prediction_length=horizon,target_dim=1,feat_dynamic_real_dim=0,past_feat_dynamic_real_dim=0,context_length=x.shape[1],module=model).cuda().eval()
            for j in range(0,c,32):chunks.append(m.predict([v.copy() for v in x[j:j+32]]))
        elif name in ['t0','t0beta']:
            size=c if cfg['group']=='joint' else 8
            for j in range(0,c,size):
                target=torch.as_tensor(x[j:j+size][None] if cfg['group']=='joint' else x[j:j+size,None],device='cuda')
                cov=None if not cfg['calendar'] else torch.as_tensor(np.broadcast_to(calendar,(target.shape[0],2,x.shape[1]+horizon)).copy(),device='cuda')
                p=model.predict(target,horizon=horizon,quantile_levels=list(quantiles),future_covariates=cov,trim_leading_missing=True,symmetric_averaging=True,clip_nonnegative=cfg['transform']=='raw',snap_integers=cfg['transform']=='raw')
                chunks.append(p.quantiles.float().cpu().numpy().reshape(-1,horizon,len(quantiles)).transpose(0,2,1))
        elif name.startswith('timemoe'):
            mean=x.astype(np.float64).mean(-1,keepdims=True);scale=np.maximum(x.astype(np.float64).std(-1,keepdims=True,ddof=1),1e-8)
            norm=((x-mean)/scale).astype(np.float32)
            for j in range(0,c,16):
                p=model.generate(torch.as_tensor(norm[j:j+16],device='cuda'),max_new_tokens=horizon,do_sample=False,use_cache=True)
                a=p[:,-horizon:].float().cpu().numpy().astype(np.float64)*scale[j:j+16]+mean[j:j+16]
                chunks.append(a[:,None,:])
            quantiles=np.array([.5])
        elif name=='sundial':
            for j in range(0,c,8):
                torch.manual_seed(seed+1009*j);torch.cuda.manual_seed_all(seed+1009*j)
                p=model.generate(torch.as_tensor(x[j:j+8],device='cuda'),max_new_tokens=horizon,num_samples=samples,revin=True,use_cache=True)
                chunks.append(p.float().cpu().numpy())
            # Caller stores samples and computes sample decisions after physical inverse.
            quantiles=None
        elif name=='timesfm25':
            for j in range(0,c,32):
                history=torch.as_tensor(x[j:j+32],device='cuda');parts=[];remaining=horizon
                while remaining:
                    p=model(past_values=list(history[:,-256:].unbind(0)),forecast_context_len=256,force_flip_invariance=True,truncate_negative=cfg['transform']=='raw')
                    length=min(remaining,p.mean_predictions.shape[1]);parts.append(p.full_predictions[:,:length,1:10])
                    history=torch.cat([history,p.mean_predictions[:,:length]],dim=1);remaining-=length
                chunks.append(torch.cat(parts,dim=1).float().cpu().numpy().transpose(0,2,1))
            quantiles=np.arange(1,10)/10
        else:raise ValueError(name)
    result=np.concatenate(chunks,axis=0).transpose(1,2,0)
    assert result.shape[1:]==(horizon,c) and np.isfinite(result).all(),result.shape
    return result,quantiles

def run(args):
    settings();data=Data();name=args.model;dest=RUN/'experts'/name
    chosen=configs(name)
    if args.config:chosen=[r for r in chosen if r['name'] in args.config]
    dest.mkdir(parents=True,exist_ok=True)
    try:model=load(name)
    except Exception:
        write(dest/'load_failure.json',dict(traceback=traceback.format_exc(),model=name));raise
    versions={k:md.version(k) for k in ['torch','numpy','pandas','transformers','huggingface-hub']}
    write(dest/'environment.json',dict(versions=versions,gpu=torch.cuda.get_device_name(),source_sha=sha(__file__)))
    for cfg in chosen:
        for o in args.origins:
            target=dest/cfg['name']/str(o);target.mkdir(parents=True,exist_ok=True)
            if (target/'complete.json').exists():continue
            try:
                x,scale=inputs(data.values,o,cfg,name);changed=data.values.copy();changed[o:]=1e12
                assert all(np.array_equal(a,b) for a,b in zip((x,scale),inputs(changed,o,cfg,name)))
                clock=data.clock[o-x.shape[1]:o+args.horizon].T.astype(np.float32)
                start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
                seeds=[42,1903,2026] if name=='sundial' else [42];results=[];checks=[]
                for seed in seeds:
                    raw,q=forward(model,name,x,cfg,clock,args.horizon,seed+1000003*o)
                    physical=inverse(raw,scale,cfg['transform']);results.append(physical)
                    np.save(target/f'native_seed{seed}.npy',physical)
                if name=='sundial':
                    samples=np.concatenate(results);values=np.quantile(samples,np.arange(1,10)/10,axis=0);q=np.arange(1,10)/10
                    np.save(target/'mean.npy',samples.mean(0));np.save(target/'median.npy',np.median(samples,axis=0))
                else:values=results[0]
                np.save(target/'quantiles.npy',values)
                torch.cuda.synchronize()
                meta=dict(model=name,config=cfg,origin=o,horizon=args.horizon,quantiles=[float(v) for v in q],shape=list(values.shape),seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),data=data.fingerprint,source_sha=sha(__file__),prefix_inputs_verified=True)
                if o in DEV and args.horizon==289:meta['dev_scores']={str(float(lev)):evaluate(data,o,values[k]) for k,lev in enumerate(q)}
                write(target/'complete.json',meta);print('EXPERT_OK',TRACK,name,cfg['name'],o,meta['seconds'],flush=True)
            except Exception:
                write(target/'failure.json',dict(traceback=traceback.format_exc(),config=cfg,origin=o));print('EXPERT_FAIL',TRACK,name,cfg['name'],o,traceback.format_exc(),flush=True)
                gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('--config',nargs='+');p.add_argument('--origins',type=int,nargs='+',default=DEV);p.add_argument('--horizon',type=int,default=289)
    run(p.parse_args())
