"""GPU Grid273 calibration to owned aggregate scores and exact-RMSE fusion."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

THRESHOLDS=(0,10000,100000)
LEVELS=np.array([.01,.05,.1,.25,.5,.75,.9,.95,.99])
MASS=np.diff(np.r_[0,(LEVELS[:-1]+LEVELS[1:])/2,1])
NATIVE_MASS=np.r_[.15,np.full(7,.1),.15]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def metric(p,q,y):
    e=abs(p[:,None]-y);inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
    r=[np.sum(q*e)/len(p),np.sqrt(np.sum(q*e**2)/len(p))]
    for threshold in THRESHOLDS:
        m=y>0 if threshold==0 else y>=threshold
        r.append(100*np.sum(q*m*inv*e)/np.sum(q*m))
    return np.array(r)
def make_support(gridroot,out):
    data=gridroot/'input/data';train=pd.read_csv(data/'grid_train.csv');truth=train.iloc[:,1:].to_numpy(float)
    all_q=[];sun_q=[];tiny=[];time=np.arange(1728);dates=pd.to_datetime(train.timestamp)
    for phase in range(288):
        distance=abs(time%288-phase);mask=np.minimum(distance,288-distance)<=6
        all_q.append(np.quantile(truth[mask],LEVELS,axis=0));sm=mask&(dates.dt.dayofweek.to_numpy()==6)
        sun_q.append(np.quantile(truth[sm],LEVELS,axis=0))
        tiny.append(np.mean((truth[mask]>0)&(truth[mask]<=1000),axis=0))
    index=(1728+np.arange(289))%288
    empirical=np.stack(all_q)[index].transpose(1,0,2);sunday=np.stack(sun_q)[index].transpose(1,0,2)
    paths=[gridroot/f'rebuilt/foundation/fwd/{family}/{transform}/1728/quantiles.npy' for family,transform in [('chronos','raw'),('toto1b','log_joint')]]
    native=[np.maximum(np.load(p,allow_pickle=False),0.) for p in paths]
    assert all(q.shape==(9,289,273) and np.isfinite(q).all() for q in native)
    values=np.concatenate([native[0],native[1],empirical,sunday]).reshape(36,-1).T
    n=len(values);values=np.c_[values,np.tile([1.,10.,100.,1000.],(n,1)),np.zeros(n),np.tile(1.5*truth.max(0),289)]
    tiny_fraction=np.clip(np.stack(tiny)[index].ravel()*.05,1e-7,.05)
    np.save(out/'support.npy',values);np.save(out/'tiny_fraction.npy',tiny_fraction)
    write(out/'SUPPORT_SOURCES.json',dict(data_sha256=sha(data/'grid_train.csv'),native={str(p):sha(p) for p in paths},
             shape=list(values.shape),quantile_levels=LEVELS.tolist(),history_only=True,formal_hidden_labels_available=False))
    return values,tiny_fraction
def prior(values,tiny,group_weights):
    group_weights=np.array(group_weights,float);group_weights/=group_weights.sum()
    mass=np.r_[group_weights[0]*NATIVE_MASS,group_weights[1]*NATIVE_MASS,group_weights[2]*MASS,group_weights[3]*MASS]
    q=np.zeros(values.shape);q[:,:36]=mass[None]*(1-tiny[:,None]-2e-7)
    q[:,36:40]=tiny[:,None]*np.array([.15,.2,.25,.4]);q[:,40:]=1e-7
    assert np.all(q>0);return q/q.sum(1,keepdims=True)
def fit(values,preds,scores,pr,label,out):
    n,k=values.shape;scale=scores[0];inv=np.divide(1.,values,out=np.zeros_like(values),where=values>0)
    masks=[values>0,values>=10000,values>=100000];freq=[np.sum(pr*m)/n for m in masks]
    fields=[];target=[]
    for p,s in zip(preds,scores):
        e=abs(p[:,None]-values);fields.extend([e/scale[0],e*e/scale[1]**2]);target.extend([s[0]/scale[0],(s[1]/scale[1])**2])
        for j,m in enumerate(masks):fields.append(m*(100*e*inv-s[j+2])/(scale[j+2]*freq[j]));target.append(0.)
    f=np.stack(fields,-1);del fields
    center=np.sum(pr[...,None]*f,1);z=f-center[:,None];del f
    weighted=(z*np.sqrt(pr[...,None])).reshape(-1,z.shape[-1]);cov=weighted.T@weighted/n;del weighted
    diagonal=np.sqrt(np.maximum(np.diag(cov),1e-24));corr=cov/diagonal[:,None]/diagonal[None,:]
    eig,rotation=np.linalg.eigh(corr);whitening=(rotation/diagonal[:,None])/np.sqrt(np.maximum(eig,1e-10))[None]
    phi=(z.reshape(-1,z.shape[-1])@whitening).reshape(z.shape);del z
    desired=(np.array(target)-center.mean(0))@whitening
    pt=torch.tensor(phi,device='cuda',dtype=torch.float64);del phi
    lp=torch.tensor(np.log(pr),device='cuda',dtype=torch.float64);dt=torch.tensor(desired,device='cuda',dtype=torch.float64)
    def dual(v,ridge):
        vt=torch.as_tensor(v,device='cuda',dtype=torch.float64);logits=lp+pt@vt;q=torch.softmax(logits,1)
        loss=torch.logsumexp(logits,1).mean()-dt@vt+.5*ridge*(vt@vt)
        gradient=(q[...,None]*pt).sum((0,1))/n-dt+ridge*vt
        return loss.item(),gradient.cpu().numpy()
    v=np.zeros(len(target));h=1e-5;g=dual(v,1e-6)[1];checks=[]
    for i in (0,9,24,len(v)-1):
        shift=np.eye(len(v))[i]*h;checks.append(abs((dual(v+shift,1e-6)[0]-dual(v-shift,1e-6)[0])/(2*h)-g[i]))
    assert max(checks)<1e-3
    stages=[]
    for ridge in (1e-5,1e-10):
        result=minimize(lambda x:dual(x,ridge),v,jac=True,method='L-BFGS-B',options=dict(maxiter=2000,ftol=1e-14,gtol=1e-10,maxls=60));v=result.x
        stages.append(dict(ridge=ridge,success=bool(result.success),iterations=int(result.nit),message=str(result.message)))
    q=torch.softmax(lp+pt@torch.tensor(v,device='cuda'),1).cpu().numpy();fitted=np.stack([metric(p,q,values) for p in preds])
    error=float(abs(fitted/scores-1).max()*100)
    np.savez_compressed(out/f'posterior_{label}.npz',probabilities=q,dual=v,whitening=whitening,prior=pr,metric_predictions=fitted)
    rec=dict(label=label,max_score_fit_error_pct=error,gradient_max_error=max(checks),stages=stages,
             kl=float(np.mean(np.sum(q*np.log(np.maximum(q,1e-300)/pr),1))),eigenvalues=eig.tolist())
    del pt,lp,dt;torch.cuda.empty_cache();print('GRID_FIT',json.dumps(rec),flush=True)
    return q,rec

class Risk:
    def __init__(self,values,qs,preds,scores):
        self.ps=preds;self.scores=scores;self.base=preds[-1];self.basis=preds[:-1]-self.base;self.n=len(values)
        self.distance=np.mean((preds[:,None]-preds[None])**2,2);k=len(self.basis);self.dw=np.r_[np.eye(k),-np.ones((1,k))]
        self.q=torch.tensor(np.stack(qs),device='cuda',dtype=torch.float64);self.y=torch.tensor(values,device='cuda',dtype=torch.float64)
        self.b=torch.tensor(self.basis,device='cuda',dtype=torch.float64);inv=torch.where(self.y>0,1/torch.clamp(self.y,min=1e-300),0)
        self.weights=[]
        for threshold in THRESHOLDS:
            mask=self.y>0 if threshold==0 else self.y>=threshold
            self.weights.append(self.q*mask*inv*100/(self.q*mask).sum((1,2))[:,None,None])
        self.last=None
    def eval(self,theta):
        if self.last is not None and np.array_equal(theta,self.last[0]):return self.last[1:]
        p=self.base+theta@self.basis;w=np.r_[theta,1-theta.sum()];r2=self.scores[:,1]**2
        rms=np.sqrt(max(w@r2-.5*w@self.distance@w,1));grad=self.dw.T@(r2-self.distance@w)/(2*rms)
        lo=np.where(w>=0,self.scores[:,1]-.00005,self.scores[:,1]+.00005);hi=np.where(w>=0,self.scores[:,1]+.00005,self.scores[:,1]-.00005)
        interval=[float(np.sqrt(max(w@(lo*lo)-.5*w@self.distance@w,0))),float(np.sqrt(max(w@(hi*hi)-.5*w@self.distance@w,0)))]
        pt=torch.tensor(p,device='cuda',dtype=torch.float64);e=pt[:,None]-self.y;ae=abs(e);sgn=torch.sign(e)
        risk=[(self.q*ae).sum((1,2))/self.n,torch.full((len(self.q),),rms,device='cuda',dtype=torch.float64)]
        jac=[(self.q*sgn).sum(2)/self.n,torch.zeros_like(self.q[:,:,0])]
        for weights in self.weights:risk.append((weights*ae).sum((1,2)));jac.append((weights*sgn).sum(2))
        risk=torch.stack(risk,1).cpu().numpy();jac=torch.einsum('mjn,kn->mjk',torch.stack(jac,1),self.b).cpu().numpy();jac[:,1]=grad
        self.last=(theta.copy(),risk,jac,p,interval);return self.last[1:]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--gridroot',type=Path,required=True);a=ap.parse_args();out=a.root/'results';out.mkdir(exist_ok=True)
    torch.set_num_threads(4);assert torch.cuda.is_available()
    records=json.loads((a.root/'inputs/scored_files.json').read_text());frames=[]
    for r in records:
        p=a.root/'inputs'/r['filename'];assert sha(p)==r['sha256'];frames.append(pd.read_csv(p))
    assert all(f.shape==(289,274) and f.columns.equals(frames[-1].columns) and f.timestamp.equals(frames[-1].timestamp) for f in frames)
    preds=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in records]);base=preds[-1];scale=scores[0]
    distance=np.mean((preds[:,None]-preds[None])**2,2);gram=(scores[:,1,None]**2+scores[None,:,1]**2-distance)/2
    eig=np.linalg.eigvalsh(gram);assert eig.min()>-2000,eig
    values,tiny=make_support(a.gridroot,out);qs=[];fits=[]
    for label,groups in [('balanced',(.2,.2,.4,.2)),('sunday',(.1,.1,.3,.5)),('native',(.3,.3,.25,.15))]:
        pr=prior(values,tiny,groups);q,record=fit(values,preds,scores,pr,label,out);fits.append(record);qs.append(q)
        write(out/'CALIBRATION_FITS.json',fits)
    if max(r['max_score_fit_error_pct'] for r in fits)>.1:
        write(out/'GRID_REPORT.json',dict(fits=fits,selected=None,reason='Scored moment calibration failed reliability gate.',official_result=None));return
    engine=Risk(values,qs,preds,scores);rows=[];k=len(engine.basis)
    for cap,budget,allow in ((.999,.08,.005),(.995,.12,.01),(.99,.18,.02)):
        for objective_scale in (scale,scores[-1]):
            def objective(x):
                risk,jac,_,_=engine.eval(x);value=(risk/objective_scale).mean(1);ix=np.argmax(value)
                return value[ix]+.000003*(x@x),(jac[ix]/objective_scale[:,None]).mean(0)+.000006*x
            def con(x):
                risk,_,p,interval=engine.eval(x);delta=p-base;guard=scores[-1]*(1+allow);guard[2]=scores[-1,2]*.98
                return np.r_[(guard-risk).ravel()/np.tile(scores[-1],len(qs)),cap-interval[1]/scores[-1,1],
                             np.min(p/np.maximum(base,1))-.001,budget-abs(delta).mean()/scores[-1,0],budget-np.sqrt(np.mean(delta*delta))/scores[-1,1]]
            solutions=[]
            for start in (np.zeros(k),np.eye(k)[0]*.1):
                r=minimize(objective,start,jac=True,method='SLSQP',bounds=[(-4.,4.)]*k,constraints=[dict(type='ineq',fun=con)],options=dict(maxiter=180,ftol=1e-10))
                if con(r.x).min()>-2e-7:solutions.append((objective(r.x)[0],r))
            row=dict(label=f'grid_affine_{len(rows)}',cap=cap,budget=budget,allow=allow,objective_scale=objective_scale.tolist(),eligible=False)
            if solutions:
                _,r=min(solutions,key=lambda v:v[0]);risk,jac,p,interval=engine.eval(r.x)
                gains=100*(1-np.mean(risk/scale,1)/np.mean(scores[-1]/scale));relative=100*(risk/scores[-1]-1)
                row.update(eligible=bool(gains.min()>.2),affine_weights=np.r_[r.x,1-r.x.sum()].tolist(),coefficients=r.x.tolist(),
                           expected_metrics=risk.tolist(),changes_pct_vs_v5=relative.tolist(),fixed_r70_composite_gain_pct=gains.tolist(),
                           worst_r70_gain_pct=float(gains.min()),rmse_interval=interval,constraint_min=float(con(r.x).min()))
                np.save(out/(row['label']+'.npy'),p.reshape(289,273))
            rows.append(row);write(out/'SEARCH_PROGRESS.json',rows);print('GRID_AFFINE',json.dumps(row),flush=True)
    selected=max((r for r in rows if r['eligible']),key=lambda r:r['worst_r70_gain_pct'],default=None)
    if selected:
        p=np.load(out/(selected['label']+'.npy'));frame=frames[-1].copy();frame[frame.columns[1:]]=p
        path=out/'grid273_SCORE_CALIBRATED_V7.csv';frame.to_csv(path,index=False,float_format='%.10f');np.testing.assert_allclose(pd.read_csv(path).iloc[:,1:],p,rtol=1e-14,atol=1e-8)
        selected['candidate_sha256']=sha(path)
    write(out/'GRID_REPORT.json',dict(fits=fits,candidates=rows,selected=selected,gpu=torch.cuda.get_device_name(),source_sha256=sha(Path(__file__)),
           score_input_sha256=sha(a.root/'inputs/scored_files.json'),gram_eigenvalues=eig.tolist(),official_result=None,
           backbone_training=False,gpu_distribution_calibration=True,independent_validation=False,portal_action=False))
    print('GRID_FINISHED',json.dumps(selected),flush=True)
if __name__=='__main__':main()
