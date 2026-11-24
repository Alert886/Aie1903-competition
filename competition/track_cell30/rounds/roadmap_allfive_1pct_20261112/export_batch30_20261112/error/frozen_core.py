"""Frozen Cisco latent features and one supervised rank4 output adapter."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('DO_NOT_TRACK','1')
import argparse,json,time,hashlib,importlib,importlib.metadata,platform,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend,sdpa_kernel
from cisco_tsm import CiscoTsmMR,TimesFmHparams,TimesFmCheckpoint

HERE=Path(__file__).resolve().parent
CHECKPOINT=Path('/root/aie1903/cisco_forecast_20261111/weights/torch_model.pt')
LEVELS=np.array([.01,.05,.1,.2,.25,.3,.4,.5,.6,.7,.75,.8,.9,.95,.99])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

class Head(nn.Module):
    def __init__(self,mean,std):
        super().__init__();self.register_buffer('h_mean',mean);self.register_buffer('h_std',std)
        self.a=nn.Linear(1280,4,bias=False);self.b=nn.Linear(4,2048)
        nn.init.normal_(self.a.weight,std=.02);nn.init.zeros_(self.b.weight);nn.init.zeros_(self.b.bias)
    def forward(self,h):return self.b(self.a((h-self.h_mean)/self.h_std)).reshape(-1,128,16)

def objective(pred,y,w):
    q=pred[...,1:].sort(dim=-1).values;error=(y[...,None]-q)/1e6
    levels=torch.as_tensor(LEVELS,device=pred.device,dtype=pred.dtype)
    pinball=2*torch.maximum(levels*error,(levels-1)*error).mean(-1)
    square=((pred[...,0]-y)/1e6)**2;absolute=(q[...,7]-y).abs()/1e6
    return ((.3*square+.3*absolute+.4*pinball)*w).sum()/w.sum()

def predict128(model,contexts):
    hidden=[]
    def capture(module,args):
        h=args[0][:,-1,:];assert h.shape[-1]==1280 and torch.isfinite(h).all();hidden.append(h.detach().clone())
    hook=model._model.horizon_ff_layer.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):result=model.forecast(contexts,horizon_len=128,batch_size=8,restrict_quantiles=False)
    finally:hook.remove()
    h=torch.cat(hidden).cpu().numpy().copy();n=len(contexts)
    assert len(h) in (n,math.ceil(n/8)*8);h=h[:n]
    mean=np.stack([r['mean'] for r in result]);q=np.stack([np.stack([r['quantiles'][str(float(level))] for level in LEVELS],axis=-1) for r in result])
    base=np.concatenate([mean[...,None],q],axis=-1).astype(np.float32)
    scale=np.array([max(float(np.std(c[-512:].astype(np.float64))),1.) for c in contexts],dtype=np.float32)
    assert h.shape==(n,1280) and base.shape==(n,128,16) and np.isfinite(base).all()
    return h,base,scale

def cache_training(model,history,o):
    n=len(history);cuts=np.rint(np.linspace(128,n-256,32)).astype(int)
    assert len(np.unique(cuts))==32 and cuts.min()>=128 and cuts.max()+127<n-128
    multiplicity=np.zeros(n,dtype=int)
    for cut in cuts:multiplicity[cut:cut+128]+=1
    contexts=[];ys=[];weights=[];labels=[];cells=[];origins=[]
    for cut in cuts:
        for cell in range(30):
            contexts.append(history[:cut,cell].astype(np.float32));ys.append(history[cut:cut+128,cell]);weights.append(1/multiplicity[cut:cut+128]);labels.append(np.arange(cut,cut+128));cells.append(cell);origins.append(cut)
    print('ENCODE_TRAIN',o,len(contexts),'cases',flush=True);h,base,scale=predict128(model,contexts)
    v=n-128;vh,vbase,vscale=predict128(model,[history[:v,j].astype(np.float32) for j in range(30)])
    arrays={'h':h,'base':base,'scale':scale,'target':np.stack(ys).astype(np.float32),'weight':np.stack(weights).astype(np.float32),
        'label_rows_weekday':np.stack(labels),'cells':np.array(cells),'context_cuts':np.array(origins),
        'val_h':vh,'val_base':vbase,'val_scale':vscale,'val_target':history[v:].T.astype(np.float32),'val_label_rows_weekday':np.arange(v,n)}
    assert arrays['label_rows_weekday'].max()<arrays['val_label_rows_weekday'].min() and arrays['val_label_rows_weekday'].max()<n
    np.savez_compressed(HERE/'trained'/f'{o}_training_cache.npz',**arrays)
    return arrays

def train_head(arrays,o):
    device='cuda';torch.manual_seed(1903);rng=np.random.default_rng(1903)
    h=torch.tensor(arrays['h'],device=device);base=torch.tensor(arrays['base'],device=device);scale=torch.tensor(arrays['scale'],device=device)
    y=torch.tensor(arrays['target'],device=device);w=torch.tensor(arrays['weight'],device=device)
    head=Head(h.mean(0),h.std(0,unbiased=False).clamp_min(.1)).to(device)
    assert sum(p.numel() for p in head.parameters())==15360
    with torch.no_grad():assert torch.equal(base+head(h)*scale[:,None,None],base)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01);curve=[]
    for step in range(100):
        idx=torch.as_tensor(rng.choice(len(h),64,replace=False),device=device)
        prediction=base[idx]+head(h[idx])*scale[idx,None,None];value=objective(prediction,y[idx],w[idx])
        assert torch.isfinite(value);optimizer.zero_grad(set_to_none=True);value.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.);assert torch.isfinite(norm);optimizer.step()
        if step in (0,24,49,74,99):
            curve.append({'step':step+1,'sampled_training_loss':float(value.detach()),'gradient_norm_before_clip':float(norm)})
            print('TRAIN_HEAD',o,step+1,round(curve[-1]['sampled_training_loss'],6),flush=True)
    assert all(torch.isfinite(p).all() for p in head.parameters())
    vh=torch.tensor(arrays['val_h'],device=device);vb=torch.tensor(arrays['val_base'],device=device);vs=torch.tensor(arrays['val_scale'],device=device);vy=torch.tensor(arrays['val_target'],device=device)
    with torch.no_grad():
        prediction=vb+head(vh)*vs[:,None,None]
        old=float(objective(vb.double(),vy.double(),torch.ones_like(vy,dtype=torch.float64)))
        new=float(objective(prediction.double(),vy.double(),torch.ones_like(vy,dtype=torch.float64)))
    used=bool(new<=old);assert np.isfinite(old) and np.isfinite(new)
    params={'a_weight':head.a.weight.detach().cpu().numpy(),'b_weight':head.b.weight.detach().cpu().numpy(),'b_bias':head.b.bias.detach().cpu().numpy(),
        'h_mean':head.h_mean.cpu().numpy(),'h_std':head.h_std.cpu().numpy()}
    np.savez_compressed(HERE/'trained'/f'{o}_head.npz',**params)
    report={'steps':100,'parameters':15360,'train_cases':len(h),'unique_training_time_rows':len(np.unique(arrays['label_rows_weekday'])),
        'training_max_label_original':int(arrays['label_rows_weekday'].max()+290),'validation_first_label_original':int(arrays['val_label_rows_weekday'].min()+290),
        'validation_last_label_original':int(arrays['val_label_rows_weekday'].max()+290),'validation_control_loss':old,'validation_head_loss':new,
        'use_head_by_prefix_validation':used,'curve':curve,'validation_loss_not_official_metrics':True}
    print('PREFIX_VALIDATION',o,old,new,'USE_HEAD',used,flush=True)
    return head,report

def rollout(model,history,head=None):
    contexts=[history[:,j].astype(np.float32).copy() for j in range(30)];chunks=[];trace={}
    for stage in range(3):
        h,base,scale=predict128(model,contexts);value=base.copy()
        if head is not None:
            with torch.no_grad():delta=head(torch.tensor(h,device='cuda')).cpu().numpy()*scale[:,None,None]
            assert np.isfinite(delta).all();value+=delta
        assert np.isfinite(value).all();chunks.append(value)
        trace.update({f'h_{stage}':h,f'base_{stage}':base,f'scale_{stage}':scale,
            f'context_rows_{stage}':np.array([len(c) for c in contexts])})
        if stage<2:contexts=[np.concatenate([c,value[j,:,0].astype(np.float32)]) for j,c in enumerate(contexts)]
    value=np.concatenate(chunks,axis=1)[:,:289]
    return value,trace

def run(model,o):
    path=HERE/'inputs'/f'{o}.npz';meta=read(path.with_suffix('.json'));dest=HERE/'trained'/f'{o}.npz'
    if dest.exists():raise FileExistsError(dest)
    assert sha(path)==meta['input_sha256'] and sha(HERE/'PREDECLARED.json')==meta['plan_sha256']
    assert not meta['evaluation_future_truth_present'] and not meta['new_sunday_access'] and meta['maximum_observation_original']==o-1
    with np.load(path,allow_pickle=False) as data:history=data['history'].copy();future=data['future_timestamps'].copy()
    assert history.shape==(o-290,30) and np.isfinite(history).all()
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats();arrays=cache_training(model,history,o);head,report=train_head(arrays,o)
    control,ct=rollout(model,history)
    if report['use_head_by_prefix_validation']:
        fitted,ft=rollout(model,history,head);np.testing.assert_array_equal(ft['h_0'],ct['h_0'])
    else:fitted=control.copy();ft=ct
    saved={'control_mean':control[...,0].T,'control_quantiles':control[...,1:].transpose(2,1,0),
        'fitted_mean':fitted[...,0].T,'fitted_quantiles':fitted[...,1:].transpose(2,1,0),'levels':LEVELS,'future_timestamps':future}
    np.savez_compressed(dest,**saved)
    np.savez_compressed(HERE/'trained'/f'{o}_rollout_trace.npz',**{**{'control_'+k:v for k,v in ct.items()},**{'fitted_'+k:v for k,v in ft.items()}})
    assert all(not p.requires_grad and p.grad is None for p in model._model.parameters())
    report.update({'origin':o,'input_sha256':sha(path),'output_sha256':sha(dest),'script_sha256':sha(Path(__file__)),
        'no_current_forecast_truth_used':True,'backbone_frozen':True,'seconds':time.perf_counter()-started,'peak_gpu_bytes':torch.cuda.max_memory_allocated()})
    write(dest.with_suffix('.json'),report);print('FINISHED',o,round(report['seconds'],2),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--origins',nargs='+',type=int,default=[1728]);args=parser.parse_args()
    assert set(args.origins).issubset({861,1150,1439,1728})
    torch.set_num_threads(4);torch.manual_seed(1903);np.random.seed(1903);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available() and sha(CHECKPOINT)=='7c10af07f9ee49c9afb22a22967300c82697c5390342e9ec88faf6c396583734'
    sources={}
    for name,reference in read(HERE/'source_reference.json').items():
        path=Path(importlib.import_module(name).__file__);sources[name]={'path':str(path),'sha256':sha(path)};assert sha(path)==reference['sha256']
    out=HERE/'trained';out.mkdir(exist_ok=True)
    write(out/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'cisco_tsm':importlib.metadata.version('cisco-tsm'),'timesfm':importlib.metadata.version('timesfm'),'gpu':torch.cuda.get_device_name(0),
        'checkpoint_sha256':sha(CHECKPOINT),'sources':sources,'script_sha256':sha(Path(__file__))})
    hparams=TimesFmHparams(num_layers=25,num_heads=16,model_dims=1280,input_patch_len=32,output_patch_len=128,context_len=512,
        horizon_len=128,per_core_batch_size=8,use_positional_embedding=False,backend='gpu',quantiles=LEVELS.tolist())
    model=CiscoTsmMR(hparams=hparams,checkpoint=TimesFmCheckpoint(path=str(CHECKPOINT)),agg_factor=60)
    for p in model._model.parameters():p.requires_grad_(False)
    model._model.eval()
    def finite(module,args,output):assert torch.isfinite(output).all(),'Nonfinitebackbone before upstreamnan_to_num'
    model._model.register_forward_hook(finite)
    for o in args.origins:run(model,o)
    write(HERE/'TERMINAL.json',{'status':'complete','origins':args.origins,'new_backbone_training':False,'new_small_head_training':True,'official_submission':False})

if __name__=='__main__':
    try:main()
    except Exception as e:
        write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
