import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json,hashlib,time,platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
from risk_reference import risks
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

class Head(nn.Module):
    def __init__(self,hm,hs,xm,xs,use_history):
        super().__init__();self.use_history=use_history
        for name,v in [('h_mean',hm),('h_std',hs),('x_mean',xm),('x_std',xs)]:self.register_buffer(name,v)
        self.a=nn.Linear(1280,4,bias=False);self.b=nn.Linear(36,32);self.c=nn.Linear(32,5)
        nn.init.normal_(self.a.weight,std=.02);nn.init.zeros_(self.c.weight);nn.init.zeros_(self.c.bias)
    def forward(self,h,x,p):
        state=self.a((h-self.h_mean)/self.h_std) if self.use_history else torch.zeros((len(h),4),device=h.device,dtype=h.dtype)
        state=state[:,None].expand(-1,x.shape[1],-1);query=(x-self.x_mean)/self.x_std
        return .15*p[...,None]*torch.tanh(self.c(torch.nn.functional.silu(self.b(torch.cat([query,state],-1)))))

def fit(arrays,arm,o):
    torch.manual_seed(1903);rng=np.random.default_rng(1903);device='cuda'
    data={k:torch.tensor(v,device=device,dtype=torch.float32) for k,v in arrays.items() if k.rsplit('_',1)[-1] in ('x','h','p','y','weight')}
    h,x,p,y,w=[data['train_'+k] for k in ('h','x','p','y','weight')];cw=w.sum(1);hm=(h*cw[:,None]).sum(0)/cw.sum();hs=(((h-hm).square()*cw[:,None]).sum(0)/cw.sum()).sqrt().clamp_min(.1)
    xm=(x*w[...,None]).sum((0,1))/w.sum();xs=(((x-xm).square()*w[...,None]).sum((0,1))/w.sum()).sqrt().clamp_min(.1)
    head=Head(hm,hs,xm,xs,arm=='latent').to(device);assert sum(z.numel() for z in head.parameters())==6469
    with torch.no_grad():
        assert torch.count_nonzero(head(h[:2],x[:2],p[:2]))==0
        reference=risks(p[...,None].expand(-1,-1,5),y,w).diag().clamp_min(1e-12)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01);curve=[]
    for step in range(100):
        idx=torch.tensor(rng.choice(len(h),min(32,len(h)),replace=False),device=device)
        pred=p[idx,...,None]+head(h[idx],x[idx],p[idx]);loss=(risks(pred,y[idx],w[idx]).diag()/reference).mean();assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True);loss.backward();norm=nn.utils.clip_grad_norm_(head.parameters(),1.);assert torch.isfinite(norm);optimizer.step()
        if step in (0,24,49,74,99):curve.append({'step':step+1,'loss':float(loss.detach()),'gradient_norm_before_clip':float(norm)})
    vh,vx,vp,vy,vw=[data['validation_'+k] for k in ('h','x','p','y','weight')]
    with torch.no_grad():
        base=vp.double()[...,None].expand(-1,-1,5);old=risks(base,vy.double(),vw.double()).diag().cpu().numpy()
        candidate=base+head(vh,vx,vp).double();new=risks(candidate,vy.double(),vw.double()).diag().cpu().numpy();flags=new<=old
        delta=head(data['query_h'],data['query_x'],data['query_p']).cpu().numpy()*flags[None,None,:]
    assert np.isfinite(delta).all();np.savez_compressed(HERE/'trained'/f'{o}_{arm}_head.npz',**{k:v.detach().cpu().numpy() for k,v in head.state_dict().items()})
    train_labels=arrays['train_labels'];val_labels=arrays['validation_labels']
    report={'arm':arm,'parameters':6469,'history_branch_active':arm=='latent','control_lower_effective_capacity':True,
        'steps':100,'train_cases':len(h),'training_time_rows':int(np.sum(arrays['train_weight'])/30),
        'training_max_label':int(train_labels.max()),'validation_first_label':int(val_labels[val_labels>=0].min()),'validation_last_label':int(val_labels.max()),
        'validation_entire_source_origin':int(arrays['validation_source'][0]),'serve_flags':flags.tolist(),
        'validation_source_matching_risks':old.tolist(),'validation_head_matching_risks':new.tolist(),'curve':curve,
        'training_source_matching_risk_reference':reference.cpu().numpy().tolist(),'no_final_refit':True}
    print('SOURCE_NN',o,arm,'SERVE',flags.tolist(),flush=True)
    return delta.transpose(1,0,2),report

def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    (HERE/'trained').mkdir(exist_ok=True)
    write(HERE/'trained/environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'gpu':torch.cuda.get_device_name(0),'public_backbone_loaded_or_updated':False,'script_sha256':sha(__file__)})
    for o in (861,1150):
        start=time.perf_counter();path=HERE/'inputs'/f'{o}.npz';meta=read(path.with_suffix('.json'));dest=HERE/'trained'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        assert sha(path)==meta['input_sha256'] and sha(HERE/'PREDECLARED.json')==meta['plan_sha256'] and sha(HERE/'risk_reference.py')==meta['risk_function_sha256']
        assert not meta['current_forecast_truth_present'] and meta['no_new_sunday_access']
        with np.load(path,allow_pickle=False) as f:arrays={k:f[k].copy() for k in f.files}
        packed={};reports={}
        for arm in ('control','latent'):packed[arm],reports[arm]=fit(arrays,arm,o)
        np.savez_compressed(dest,**packed);write(dest.with_suffix('.json'),{'origin':o,'arms':reports,'input_sha256':sha(path),'output_sha256':sha(dest),
            'script_sha256':sha(__file__),'seconds':time.perf_counter()-start,'no_current_forecast_truth_used':True,'new_backbone_training':False})
    write(HERE/'TERMINAL.json',{'status':'complete','new_small_head_fits':4,'public_backbone_loaded_or_updated':False,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'official_submission':False});raise
