"""Paired scalarization/MGDA residual training; five real losses, weekday prefixes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='8'
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.ndimage import uniform_filter1d
from cdf_joint import OS,H,EVAL,resolved,score

P=Path(__file__).resolve().parent
DEVICE='cuda'

def features(o,bank,weekday):
    b=bank[f'latest_{o}'].astype(float);q=bank[f'quantiles_{o}'];hist=weekday[:o-290]
    vals=[np.log(np.maximum(b,100)/1e6)]
    for k in [2,6,10,14,18,20]:vals.append(np.log(np.maximum(q[k],100)/np.maximum(b,100)))
    vals.append((q[18]-q[2])/np.maximum(b,1e5))
    # Only source observations that exist before origin are used, including short histories.
    for period in [12,72,288]:
        block=hist[-min(len(hist),period):]
        for stat in [np.mean(block,0),np.median(block,0)]:vals.append(np.log(np.maximum(stat[None],100)/np.maximum(b,100)))
    if len(hist)>=288:
        lag=uniform_filter1d(hist[-288:],size=12,axis=0,mode='wrap')[np.arange(H)%288]
    else:lag=np.broadcast_to(np.mean(hist,0),b.shape)
    vals.append(np.log(np.maximum(lag,100)/np.maximum(b,100)))
    ix,ch=resolved(o)
    if ix:
        yy=weekday[np.array(ix)-290];pb=np.stack([bank[f'latest_{s}'][h] for s,h in ch]);err=(yy-pb)/np.maximum(pb,1e5)
        prior=[np.clip(err.mean(0),-1,1),np.clip(np.median(err,0),-1,1),np.mean(err>0,0)-.5]
        for cutoff in [3e5,1e6]:
            m=yy>=cutoff;den=m.sum(0);prior.append(np.divide((np.sign(pb-yy)/np.maximum(yy,1)*m).sum(0),den,out=np.zeros(30),where=den>0)*1e6)
    else:prior=[np.zeros(30)]*5
    vals.extend([np.broadcast_to(v[None],b.shape) for v in prior])
    t=(o+np.arange(H)-2)%288
    for v in [np.sin(2*np.pi*t/288),np.cos(2*np.pi*t/288),np.sin(4*np.pi*t/288),np.cos(4*np.pi*t/288),np.arange(H)/288]:vals.append(np.broadcast_to(v[:,None],b.shape))
    x=np.stack(vals,-1);assert np.isfinite(x).all()
    return x.astype(np.float32),b.astype(np.float32)

class Residual(torch.nn.Module):
    def __init__(self,n):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(n,32),torch.nn.Tanh(),torch.nn.Linear(32,16),torch.nn.Tanh(),torch.nn.Linear(16,1))
        torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,b):return b*(1+.2*torch.tanh(self.net(x).squeeze(-1)))

def losses(y,p):
    e=abs(y-p);return torch.stack([e.mean(),torch.sqrt(torch.mean((y-p)**2)),100*torch.mean(e/y),100*torch.mean(e[y>=3e5]/y[y>=3e5]),100*torch.mean(e[y>=1e6]/y[y>=1e6])])

def train(profile,X,B,Y,xp,bp,seed=1903,kind='mlp',validation=None):
    torch.manual_seed(seed);np.random.seed(seed)
    mu=X.mean(0);sd=np.maximum(X.std(0),.1)
    tx=torch.tensor(np.clip((X-mu)/sd,-5,5),device=DEVICE);tb=torch.tensor(B,device=DEVICE);ty=torch.tensor(Y,device=DEVICE)
    model=Residual(X.shape[-1]).to(DEVICE)
    if kind=='linear':
        model.net=torch.nn.Sequential(torch.nn.Linear(X.shape[-1],1)).to(DEVICE)
        torch.nn.init.zeros_(model.net[0].weight);torch.nn.init.zeros_(model.net[0].bias)
    params=list(model.parameters());theta0=torch.nn.utils.parameters_to_vector(params).detach().clone()
    refs=losses(ty,tb).detach();trace=[];accepted=False
    checkpoints=[];best_step=0;best_min=0.;best_theta=theta0.clone()
    if validation is not None:
        vx,vb,vy=validation
        vx=torch.tensor(np.clip((vx-mu)/sd,-5,5),device=DEVICE);vb=torch.tensor(vb,device=DEVICE);vy=torch.tensor(vy,device=DEVICE)
        vref=losses(vy,vb).detach()
    for step in range(120):
        theta=torch.nn.utils.parameters_to_vector(params)
        vals=losses(ty,model(tx,tb))/refs;reg=.005*torch.mean((theta-theta0)**2)
        grads=[]
        for j in range(5):grads.append(torch.cat([v.reshape(-1) for v in torch.autograd.grad(vals[j]+reg,params,retain_graph=True)]))
        G=torch.stack(grads);gram=(G@G.T).detach().cpu().numpy().astype(float)
        if profile=='mgda':
            scaled=gram/max(np.trace(gram),1e-20)
            res=minimize(lambda a:(float(a@scaled@a),2*scaled@a),np.full(5,.2),jac=True,method='SLSQP',bounds=[(0,1)]*5,constraints=[{'type':'eq','fun':lambda a:a.sum()-1,'jac':lambda a:np.ones(5)}],options={'ftol':1e-12,'maxiter':80})
            if not res.success:break
            weights=res.x
        else:weights=np.array([.3,.3,.1,.15,.15])
        direction=torch.tensor(weights,dtype=G.dtype,device=DEVICE)@G
        dots=(G@direction).detach().cpu().numpy();norm=float(torch.linalg.norm(direction))
        if norm<1e-10:break
        old=vals.detach();current=theta.detach().clone();accepted=False;rate=.03/norm
        for attempt in range(16):
            with torch.no_grad():
                torch.nn.utils.vector_to_parameters(current-rate*direction,params)
                nxt=losses(ty,model(tx,tb))/refs
            if profile=='mgda':ok=bool(torch.all(nxt<=old+2e-7) and nxt.mean()<old.mean()-1e-8)
            else:ok=bool(float((nxt-old)@torch.tensor(weights,dtype=nxt.dtype,device=DEVICE))< -1e-8)
            if ok:accepted=True;break
            rate*=.5
        if not accepted:
            with torch.no_grad():torch.nn.utils.vector_to_parameters(current,params)
            trace.append({'step':step,'accepted':False,'gradient_inner_products':dots.tolist()});break
        if step%20==0:trace.append({'step':step,'accepted':True,'training_gain_pct':(100*(1-nxt)).tolist(),'weights':weights.tolist(),'gradient_inner_products':dots.tolist()})
        if validation is not None and step+1 in [20,60,120]:
            with torch.no_grad():vg=(1-losses(vy,.5*vb+.5*model(vx,vb))/vref).cpu().numpy()
            checkpoints.append({'step':step+1,'validation_gain_pct':(100*vg).tolist()})
            if float(vg.min())>max(best_min,1e-6):
                best_min=float(vg.min());best_step=step+1;best_theta=torch.nn.utils.parameters_to_vector(params).detach().clone()
    if validation is not None:
        with torch.no_grad():torch.nn.utils.vector_to_parameters(best_theta,params)
    with torch.no_grad():
        xp=torch.tensor(np.clip((xp-mu)/sd,-5,5),device=DEVICE);bp=torch.tensor(bp,device=DEVICE)
        # Same fixed deployment shrinkage at every historical and formal origin.
        pred=(.5*bp+.5*model(xp,bp)).cpu().numpy()
        train_gains=(100*(1-losses(ty,model(tx,tb))/refs)).cpu().numpy().tolist()
    return pred,{'training_gain_pct':train_gains,'trace':trace,'accepted_steps':step if not accepted else step+1,'validation_checkpoints':checkpoints,'selected_step':best_step if validation is not None else None,'kind':kind},model.state_dict(),mu,sd

def main():
    start=time.time();y=pd.read_csv(P/'inputs/weekday.csv').iloc[:,1:].to_numpy(np.float32);bank=np.load(P/'inputs/parent_native.npz')
    conf={'method':'normalized five-loss MGDA with full-batch training and actual-loss backtracking; matched weighted-SGD control',
          'paper':'https://proceedings.neurips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html',
          'network':[32,16,1],'steps':120,'seed':1903,'output_bound':'.2*parent','deployment_shrinkage':.5,
          'validation':'all features and target training indices strictly before each origin, reused historical windows, no official fitting'}
    (P/'conflict_plan.json').write_text(json.dumps(conf,indent=2));fb={o:features(o,bank,y[:o-290]) for o in OS};preds={};fit={}
    ckpt=P/'conflict_models';ckpt.mkdir(exist_ok=True)
    for o in EVAL+[1728]:
        ix,ch=resolved(o);X=np.stack([fb[s][0][h] for s,h in ch]).reshape(-1,fb[o][0].shape[-1]);B=np.stack([fb[s][1][h] for s,h in ch]).ravel();Y=y[np.array(ix)-290].ravel()
        assert min(ix)>=290 and max(ix)<o and len(ix)==len(set(ix))
        for profile in ['weighted','mgda']:
            pp,info,state,mu,sd=train(profile,X,B,Y,fb[o][0].reshape(-1,X.shape[-1]),fb[o][1].ravel())
            preds[f'{profile}_{o}']=pp.reshape(H,30);fit[f'{profile}_{o}']=dict(info,max_training_target=max(ix),min_training_target=min(ix))
            torch.save({'state':state,'mean':mu,'scale':sd},ckpt/f'{profile}_{o}.pt')
            print(profile,o,'train',info['training_gain_pct'],'steps',info['accepted_steps'],'secs',round(time.time()-start,1),flush=True)
        np.savez_compressed(P/'conflict_predictions.npz',**preds)
    result={'config':conf,'fits':fit,'candidates':{}}
    yy=np.concatenate([y[o-290:o-290+H] for o in EVAL]);bb=np.concatenate([bank[f'latest_{o}'] for o in EVAL]);baseline=score(yy,bb)
    for profile in ['weighted','mgda']:
        r={}
        for o in EVAL:
            yt=y[o-290:o-290+H];m=score(yt,preds[f'{profile}_{o}']);mb=score(yt,bank[f'latest_{o}']);r[str(o)]={'metrics':m.tolist(),'gain_pct':(100*(1-m/mb)).tolist()}
        p=np.concatenate([preds[f'{profile}_{o}'] for o in EVAL]);m=score(yy,p);r['pooled']={'metrics':m.tolist(),'gain_pct':(100*(1-m/baseline)).tolist()};result['candidates'][profile]=r;print(profile,r['pooled'],flush=True)
    (P/'conflict_results.json').write_text(json.dumps(result,indent=2));print('DONE',flush=True)

if __name__=='__main__':main()
