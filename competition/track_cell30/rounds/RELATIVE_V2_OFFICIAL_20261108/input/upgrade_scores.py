"""GPU aggregate-feedback calibration and RMSE-audited affine risk optimization.

Uses five owned scored forecasts. No hidden point labels are available.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

LEVELS=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])
MASS=np.diff(np.r_[0,(LEVELS[:-1]+LEVELS[1:])/2,1])
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
def features(values,preds,scores,prior):
    inv=np.divide(1.,values,out=np.zeros_like(values),where=values>0)
    masks=[values>0,values>=300000,values>=1000000]
    freq=np.array([(prior*m).sum()/len(values) for m in masks]);fields=[];target=[]
    for point,score in zip(preds,scores):
        error=abs(point[:,None]-values)
        fields.extend([error/scores[-1,0],error**2/scores[-1,1]**2])
        target.extend([score[0]/scores[-1,0],(score[1]/scores[-1,1])**2])
        for index,mask in enumerate(masks):
            fields.append(mask*(100*error*inv-score[index+2])/(scores[-1,index+2]*freq[index]))
            target.append(0.)
    return np.stack(fields,axis=-1),np.array(target)
def risks_numpy(pred,q,values):
    e=abs(pred[:,None]-values);inv=np.divide(1.,values,out=np.zeros_like(values),where=values>0)
    r=[np.sum(q*e)/len(q),np.sqrt(np.sum(q*e**2)/len(q))]
    for threshold in (0,300000,1000000):
        m=values>0 if threshold==0 else values>=threshold
        r.append(100*np.sum(q*m*e*inv)/np.sum(q*m))
    return np.array(r)
def fit(values,preds,scores,share,out):
    mass=np.r_[(1-share)*MASS,share*MASS,1e-8];mass/=mass.sum()
    prior=np.broadcast_to(mass,values.shape)
    f,target=features(values,preds,scores,prior)
    center=np.sum(prior[...,None]*f,axis=1);z=f-center[:,None]
    covariance=np.einsum('nk,nki,nkj->ij',prior,z,z)/len(values)
    eig,rot=np.linalg.eigh(covariance);whitening=rot/np.sqrt(np.maximum(eig,1e-12))[None]
    phi=np.einsum('nkd,di->nki',z,whitening);desired=(target-center.mean(0))@whitening
    pt=torch.tensor(phi,device='cuda',dtype=torch.float64)
    lp=torch.tensor(np.broadcast_to(np.log(mass),values.shape).copy(),device='cuda',dtype=torch.float64)
    dt=torch.tensor(desired,device='cuda',dtype=torch.float64)
    def dual(v,ridge):
        vt=torch.as_tensor(v,device='cuda',dtype=torch.float64);logits=lp+pt@vt
        q=torch.softmax(logits,1);loss=torch.logsumexp(logits,1).mean()-dt@vt+.5*ridge*(vt@vt)
        grad=(q[...,None]*pt).sum((0,1))/len(values)-dt+ridge*vt
        return loss.item(),grad.cpu().numpy()
    v=np.zeros(len(target));h=1e-5;g=dual(v,1e-6)[1];errs=[]
    for i in (0,5,10,19,24):
        delta=np.eye(len(v))[i]*h
        errs.append(abs((dual(v+delta,1e-6)[0]-dual(v-delta,1e-6)[0])/(2*h)-g[i]))
    assert max(errs)<1e-4
    stages=[]
    for ridge in (1e-5,1e-8):
        r=minimize(lambda x:dual(x,ridge),v,jac=True,method='L-BFGS-B',options=dict(maxiter=1000,ftol=1e-13,gtol=1e-9,maxls=45))
        v=r.x;stages.append(dict(ridge=ridge,success=bool(r.success),iterations=int(r.nit),message=str(r.message)))
    q=torch.softmax(lp+pt@torch.tensor(v,device='cuda'),1).cpu().numpy()
    fitted=np.stack([risks_numpy(p,q,values) for p in preds]);err=float(abs(fitted/scores-1).max()*100)
    np.savez_compressed(out/f'posterior_{share}.npz',probabilities=q,dual=v,whitening=whitening,prior_mass=mass,metric_predictions=fitted)
    rec=dict(share=share,score_fit_error_max_pct=err,gradient_max_error=max(errs),stages=stages,kl=float(np.mean(np.sum(q*np.log(np.maximum(q,1e-300)/prior),1))))
    print('FIT',json.dumps(rec),flush=True)
    del pt,lp,dt;torch.cuda.empty_cache()
    return q,rec

class Risk:
    def __init__(self,qs,values,preds,scores):
        self.scores=scores;self.base=preds[-1];self.basis=preds[:-1]-self.base
        self.distance=np.mean((preds[:,None]-preds[None])**2,2)
        self.r2=scores[:,1]**2;self.n=values.shape[0]
        self.q=torch.tensor(np.stack(qs),device='cuda',dtype=torch.float64)
        self.y=torch.tensor(values,device='cuda',dtype=torch.float64)
        self.b=torch.tensor(self.basis,device='cuda',dtype=torch.float64)
        self.inv=torch.where(self.y>0,1/torch.clamp(self.y,min=1e-20),0)
        self.masks=[self.y>0,self.y>=300000,self.y>=1000000]
        self.freq=[(self.q*m).sum((1,2)) for m in self.masks]
        self.mean=(self.q*self.y).sum(2);self.second=(self.q*self.y**2).sum(2)
        self.weights=np.r_[np.eye(4),-np.ones((1,4))]
        self.last=None
    def affine_rmse(self,theta):
        w=np.r_[theta,1-np.sum(theta)];mse=w@self.r2-.5*w@self.distance@w
        r=np.sqrt(max(mse,1.));g=self.weights.T@(self.r2-self.distance@w)/(2*r)
        eps=.00005
        low=np.where(w>=0,np.maximum(np.sqrt(self.r2)-eps,0),np.sqrt(self.r2)+eps)
        high=np.where(w>=0,np.sqrt(self.r2)+eps,np.maximum(np.sqrt(self.r2)-eps,0))
        interval=[np.sqrt(max(w@(low**2)-.5*w@self.distance@w,0)),np.sqrt(max(w@(high**2)-.5*w@self.distance@w,0))]
        return r,g,interval
    def eval(self,theta):
        if self.last is not None and np.array_equal(theta,self.last[0]):return self.last[1:]
        pred=self.base+theta@self.basis
        p=torch.tensor(pred,device='cuda',dtype=torch.float64)
        e=p[:,None]-self.y;ae=abs(e);sign=torch.sign(e)
        rmse,rmseg,interval=self.affine_rmse(theta)
        risk=[(self.q*ae).sum((1,2))/self.n,torch.full((len(self.q),),rmse,device='cuda')]
        grad=[(self.q*sign).sum(2)/self.n,torch.zeros_like(self.mean)]
        for mask,freq in zip(self.masks,self.freq):
            weights=self.q*mask*self.inv*100/freq[:,None,None]
            risk.append((weights*ae).sum((1,2)));grad.append((weights*sign).sum(2))
        risk=torch.stack(risk,1).cpu().numpy();jac=torch.einsum('mjn,kn->mjk',torch.stack(grad,1),self.b).cpu().numpy()
        risk[:,1]=rmse;jac[:,1]=rmseg
        self.last=(theta.copy(),risk,jac,pred,interval)
        return risk,jac,pred,interval

def optimize_affine(engine,trust,weights,mode='worst'):
    scale=engine.scores[-1];basis=engine.basis;base=engine.base
    weights=np.asarray(weights);weights=weights/weights.sum()
    def objective(x):
        risk,jac,_,_=engine.eval(x);v=(risk/scale*weights).sum(1)
        if mode=='worst':
            ix=np.argmax(v);return v[ix]+.00002*(x@x),(jac[ix]/scale[:,None]*weights[:,None]).sum(0)+.00004*x
        return v.mean()+.00002*(x@x),(jac/scale[None,:,None]*weights[None,:,None]).sum(1).mean(0)+.00004*x
    def con(x):
        risk,_,p,interval=engine.eval(x);d=p-base
        return np.r_[(1.0015-risk/scale).ravel(),.9998-interval[1]/scale[1],
                     trust-np.max(abs(d)/np.maximum(base,1)),.04-abs(d).mean()/scale[0],.04-np.sqrt(np.mean(d*d))/scale[1]]
    results=[]
    for initial in (np.zeros(4),np.array([0.,.03,-.05,.05])):
        r=minimize(lambda x:objective(x),initial,jac=True,method='SLSQP',bounds=[(-1.,1.)]*4,
                   constraints=[dict(type='ineq',fun=con)],options=dict(maxiter=120,ftol=1e-10))
        if con(r.x).min()>=-1e-7:results.append((objective(r.x)[0],r))
    if not results:return dict(trust=trust,weights=weights.tolist(),eligible=False)
    _,r=min(results,key=lambda pair:pair[0]);risks,_,pred,interval=engine.eval(r.x)
    gains=100*(1-(risks/scale).mean(1));changes=100*(risks/scale-1)
    return dict(trust=trust,weights=weights.tolist(),mode=mode,eligible=bool(gains.min()>.1),
                coefficients=r.x.tolist(),affine_weights=np.r_[r.x,1-r.x.sum()].tolist(),
                expected_metrics=risks.tolist(),model_changes_pct=changes.tolist(),worst_mean_gain_pct=float(gains.min()),
                rmse_interval=interval,solver_success=bool(r.success),constraint_min=float(con(r.x).min()))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args()
    root=args.root;out=root/'results';out.mkdir(exist_ok=True);torch.set_num_threads(4);assert torch.cuda.is_available()
    records=json.loads((root/'inputs/scored_files.json').read_text());frames=[]
    for item in records:
        p=root/'inputs'/item['filename'];assert sha(p)==item['sha256'];frames.append(pd.read_csv(p))
    assert all(f.shape==(289,31) and f.columns.equals(frames[0].columns) and f.timestamp.equals(frames[0].timestamp) for f in frames)
    preds=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in records])
    values=np.load(root/'inputs/synthetic_support.npy',allow_pickle=False);assert values.shape==(8670,43)
    rng=np.random.default_rng(1903);identity_errors=[]
    # Check the signed affine identity independently using synthetic public labels.
    y=rng.uniform(1,2e6,preds.shape[1]);public_scores=np.sqrt(np.mean((preds-y)**2,1))
    d=np.mean((preds[:,None]-preds[None])**2,2)
    for _ in range(30):
        w=rng.normal(0,.4,5);w[-1]+=1-w.sum()
        exact=np.sqrt(w@(public_scores**2)-.5*w@d@w);actual=np.sqrt(np.mean((w@preds-y)**2))
        identity_errors.append(abs(exact-actual))
    assert max(identity_errors)<1e-6
    qs=[];fit_records=[]
    for share in (.35,.5,.75):
        q,rec=fit(values,preds,scores,share,out);qs.append(q);fit_records.append(rec)
    write(out/'CALIBRATION_FITS.json',fit_records)
    assert max(r['score_fit_error_max_pct'] for r in fit_records)<.02,fit_records
    engine=Risk(qs,values,preds,scores)
    # Audit the analytic risk Jacobian away from support kinks.
    x=np.array([.023,.037,-.041,.029]);risk,jac,_,_=engine.eval(x);gradient_errors=[]
    for j in range(4):
        h=1e-6;delta=np.eye(4)[j]*h
        numerical=(engine.eval(x+delta)[0]-engine.eval(x-delta)[0])/(2*h)
        gradient_errors.append(float(np.max(abs(numerical-jac[:,:,j])/np.maximum(scores[-1],1))))
    assert max(gradient_errors)<1e-4,gradient_errors
    rows=[]
    for trust in (.03,.06,.10):
        for weight in ((1,1,1,1,1),(1,2,1,1,1),(1,1,1.5,1,1.5)):
            row=optimize_affine(engine,trust,weight);row['label']=f'affine_{trust}_{len(rows)}';rows.append(row)
            if row['eligible']:
                pred=preds[-1]+np.array(row['coefficients'])@engine.basis;np.save(out/(row['label']+'.npy'),pred.reshape(289,30))
            print('AFFINE',json.dumps(row),flush=True)
    report=dict(fits=fit_records,candidates=rows,rmse_identity_max_error=max(identity_errors),
                risk_jacobian_max_relative_error=max(gradient_errors),source_sha256=sha(Path(__file__)),
                gpu_name=torch.cuda.get_device_name(),backbone_training=False,gpu_calibration_models=len(qs),
                score_source='Five owned scored files; unchanged hidden labels and scorer assumed for affine RMSE identity.',
                official_result=None,portal_action=False,independent_validation=False)
    eligible=[r for r in rows if r['eligible']]
    chosen=max(eligible,key=lambda r:r['worst_mean_gain_pct'],default=None);report['selected']=chosen
    if chosen:
        p=np.load(out/(chosen['label']+'.npy'));assert np.isfinite(p).all() and (p>0).all()
        frame=frames[-1].copy();frame[frame.columns[1:]]=p
        path=out/'CELL30_20261108_AFFINE_RISK_BALANCED.csv';frame.to_csv(path,index=False,float_format='%.10f')
        reread=pd.read_csv(path);np.testing.assert_allclose(reread.iloc[:,1:],p,rtol=1e-14,atol=1e-8)
        report['candidate_sha256']=sha(path)
    write(out/'UPGRADE_REPORT.json',report);print('FINISHED',json.dumps(chosen),flush=True)
if __name__=='__main__':main()
