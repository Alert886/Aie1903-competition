"""Fit partially pooled GPU peak corrections to causal R70 forecast residuals."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from experiment import HORIZON,NAMES,sha,write
from r70_joint_guards_gpu import historical_slices

RIDGES=(.003,.03)
HEADS=('mae','rmse','joint')

def design(values,parent,anchor,origin):
    p=anchor.ravel()
    grid=np.arange(len(p))%273
    phase=(origin+np.repeat(np.arange(HORIZON),273))*(2*np.pi/288)
    clock=np.stack([np.ones_like(phase),np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)],-1)
    flow=np.exp(-.5*((np.log10(np.maximum(p,1.))[:,None]-np.array([5.5,6.3,7.1]))/.65)**2)
    fields=(flow[:,:,None]*clock[:,None,:]).reshape(len(p),-1)
    prefix=values[:origin]
    recent=np.log((prefix[-72:].mean(0)+100.)/(prefix[-288:].mean(0)+100.)).clip(-3.,3.)
    trend=np.log((prefix[-288:].mean(0)+100.)/(prefix.mean(0)+100.)).clip(-3.,3.)
    fields=np.column_stack([fields,recent[grid],trend[grid]])
    gate=np.clip((p-4e5)/4e5,0.,1.)
    return fields.astype('f4'),clock.astype('f4'),grid,parent[grid],gate.astype('f4')

class PeakEffects(nn.Module):
    def __init__(self,width,parents):
        super().__init__()
        self.global_effect=nn.Parameter(torch.zeros(width,3))
        self.parent_effect=nn.Parameter(torch.zeros(parents,5,3))
        self.grid_effect=nn.Parameter(torch.zeros(273,3))
    def forward(self,x,clock,grid,parent):
        return torch.tanh(x@self.global_effect+(self.parent_effect[parent]*clock[:,:,None]).sum(1)+self.grid_effect[grid])

def infer(checkpoint,values,parent,anchor,origin):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert ck['origin']==origin
    device=torch.device('cuda')
    model=PeakEffects(ck['width'],ck['parents']).to(device); model.load_state_dict(ck['state_dict']); model.eval()
    x,c,g,par,gate=design(values,parent,anchor,origin)
    def gpu(v,dtype=torch.float32):return torch.as_tensor(v,dtype=dtype,device=device)
    with torch.inference_mode():
        ratio=.10*gpu(gate)[:,None]*model(gpu(x),gpu(c),gpu(g,torch.long),gpu(par,torch.long))
    delta=(anchor.ravel()[:,None]*ratio.cpu().numpy()).reshape(289,273,3)
    return delta

def job(args,values,parent,anchors,origin):
    folder=args.output/str(origin); folder.mkdir(parents=True)
    slices=list(historical_slices(origin))
    fields=[]; clocks=[]; grids=[]; parents=[]; gates=[]; ps=[]; ys=[]
    for o,sl in slices:
        x,c,g,par,gate=design(values,parent,anchors[o],o)
        take=slice(sl.start*273,sl.stop*273)
        fields.append(x[take]);clocks.append(c[take]);grids.append(g[take]);parents.append(par[take]);gates.append(gate[take])
        ps.append(anchors[o][sl].ravel());ys.append(values[o+sl.start:o+sl.stop].ravel())
    assert max(o+s.stop-1 for o,s in slices)<origin
    device=torch.device('cuda')
    def gpu(v,dtype=torch.float32):return torch.as_tensor(v,dtype=dtype,device=device)
    x,c,gate,p,y=[gpu(np.concatenate(v)) for v in (fields,clocks,gates,ps,ys)]
    grid,par=[gpu(np.concatenate(v),torch.long) for v in (grids,parents)]
    inv=torch.where(y>0,1./y.clamp_min(1e-12),0.)
    factors=[inv/(y>0).float().mean(),inv*(y>=1e4)/(y>=1e4).float().mean(),inv*(y>=1e5)/(y>=1e5).float().mean()]
    def risk(pred):
        e=abs(pred-y[:,None])
        return torch.stack([e.mean(0),e.square().mean(0).sqrt(),*[(e*w[:,None]).mean(0) for w in factors]])
    base=risk(p[:,None]).detach()
    focus=gpu(np.array([[12.,2.,3.],[2.,16.,4.],[.10,.10,1.],[1.,1.,3.],[1.,1.,3.]]))
    focus=focus/focus.sum(0)
    changed=np.vstack([values[:origin],np.full((289,273),1e12)])
    for a,b in zip(design(values,parent,anchors[origin],origin),design(changed,parent,anchors[origin],origin)):
        np.testing.assert_array_equal(a,b)
    for ridge in RIDGES:
        torch.manual_seed(273)
        model=PeakEffects(x.shape[1],int(parent.max())+1).to(device)
        opt=torch.optim.Adam(model.parameters(),lr=.02)
        log=[]
        for step in range(1,601):
            action=model(x,c,grid,par)
            pred=(p[:,None]*(1.+.10*gate[:,None]*action)).clamp_min(1.)
            ratios=risk(pred)/base
            loss=(ratios*focus).sum(0).mean()+.001*model.global_effect.square().mean()+ridge*(model.grid_effect.square().mean()+.3*model.parent_effect.square().mean())
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step==1 or step%100==0:
                log.append(dict(step=step,loss=float(loss.detach())))
                print(origin,ridge,log[-1],flush=True)
            if step in (200,600):
                name=f'ridge{ridge}_{step}'
                checkpoint=folder/(name+'.pt')
                torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                     origin=origin,width=x.shape[1],parents=int(parent.max())+1,ridge=ridge,step=step),checkpoint)
                delta=infer(checkpoint,values,parent,anchors[origin],origin)
                np.save(folder/(name+'.npy'),delta)
                moved=float(torch.cat([p.detach().flatten() for p in model.parameters()]).norm())
                assert moved>0 and np.isfinite(delta).all()
                write(folder/(name+'.json'),dict(model='hierarchical_peak',origin=origin,max_label=max(o+s.stop-1 for o,s in slices),
                    past_slices=[(o,s.start,s.stop) for o,s in slices],heads=HEADS,ridge=ridge,step=step,gpu=torch.cuda.get_device_name(),
                    checkpoint_sha256=sha(checkpoint),prediction_sha256=sha(folder/(name+'.npy')),parameter_delta_l2=moved,
                    future_feature_mutation_equal=True,log=log))
        del model,opt
        torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','r70-predictions','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--origins',type=int,nargs='+',default=[861,1150])
    args=p.parse_args()
    assert torch.cuda.is_available() and 'RTX 5090' in torch.cuda.get_device_name()
    torch.set_num_threads(4)
    t=pd.read_csv(args.data/'grid_train.csv');values=t.iloc[:,1:].to_numpy(float)
    m=pd.read_csv(args.data/'grid_cell_membership.csv').set_index('grid_id')
    parent,_=pd.factorize(m.loc[t.columns[1:],'cell_id'])
    origins=(336,625,861,1150,1439,1728)
    anchors={o:np.load(args.r70_predictions/str(o)/'grand_pareto_5m.npy',allow_pickle=False) for o in origins}
    args.output.mkdir(parents=True)
    write(args.output/'plan.json',dict(origins=args.origins,ridges=RIDGES,steps=600,checkpoints=[200,600],heads=HEADS,
       source_sha256=sha(Path(__file__)),data_sha256=sha(args.data/'grid_train.csv'),
       r70_hashes={o:sha(args.r70_predictions/str(o)/'grand_pareto_5m.npy') for o in origins},
       retrospective_previously_explored=True,max_fraction=.10))
    for o in args.origins:job(args,values,parent,anchors,o)

if __name__=='__main__':main()
