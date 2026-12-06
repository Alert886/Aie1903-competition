"""Small bounded output adapters with chronological inner rejection."""
from scipy.optimize import minimize
from round05_fusion import metric_function
from round06_protocol import *

ARMS=['global','load3','clock5','load_clock9']

def features(d,o,b,arm):
    lo=1/(1+np.exp(2*np.clip(np.log((b+1)/(THRESHOLDS[0]+1)),-20,20)))
    hi=1/(1+np.exp(-2*np.clip(np.log((b+1)/(THRESHOLDS[1]+1)),-20,20)))
    groups=np.stack([lo,1-lo-hi,hi],-1)
    clock=np.broadcast_to(d.clock[o:o+289,None],(289,CELLS,2))
    if arm=='global':return np.ones((*b.shape,1))
    if arm=='load3':return groups
    if arm=='load_clock9':return np.concatenate([groups,groups*clock[...,0,None],groups*clock[...,1,None]],-1)
    level=np.tanh(np.log((b+1)/(d.values[:o].mean(0)+1)))
    lead=np.broadcast_to(np.linspace(-1,1,289)[:,None],b.shape)
    return np.stack([np.ones_like(b),clock[...,0],clock[...,1],level,lead],-1)

def fit(y,b,x,times):
    _,index,count=np.unique(times,return_inverse=True,return_counts=True);weights=1/count[index]
    measure=metric_function(y,b,b[...,None]*x,weights);m=x.shape[-1]
    def objective(z):
        beta=z[:m]-z[m:];score,grad=measure(beta);g=grad.mean(0)+8*beta
        return score.mean()+4*np.dot(beta,beta),np.r_[g,-g]
    def guard(z):return 1.01-measure(z[:m]-z[m:])[0]
    def guard_grad(z):g=measure(z[:m]-z[m:])[1];return np.c_[-g,g]
    sol=minimize(objective,np.zeros(2*m),jac=True,method='SLSQP',bounds=[(0,.04)]*(2*m),
        constraints=[dict(type='ineq',fun=lambda z:.04-z.sum(),jac=lambda z:-np.ones(2*m)),dict(type='ineq',fun=guard,jac=guard_grad)],
        options=dict(maxiter=250,ftol=1e-11))
    accepted=bool(sol.success and sol.x.sum()<=.040001 and guard(sol.x).min()>=-1e-6 and sol.fun<=1+1e-8)
    beta=sol.x[:m]-sol.x[m:] if accepted else np.zeros(m)
    return beta,dict(success=bool(sol.success),accepted=accepted,message=str(sol.message),objective=float(sol.fun))

def ratio(y,b,p,times):
    _,ix,count=np.unique(times,return_inverse=True,return_counts=True)
    return metric_function(y,b,(p-b)[...,None],1/count[ix])(np.ones(1))[0]

def main():
    register();d=Data();out=OUT/'bias';out.mkdir(exist_ok=True)
    reg=dict(source=sha(__file__),arms=ARMS,L1_cap=.04,L2=4,training_metric_cap=1.01,
        inner_split='latest min(144,n_unique//3) timestamps',guard='4 metrics, positive mean, worst <=0.5%',
        shrink_choices=[.5,1.],unknown_leads_unchanged=True,exposed_history=True)
    path=out/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    # Synthetic correction has a known negative direction.
    y=np.tile(np.array([1e4,THRESHOLDS[0]*2,THRESHOLDS[1]*2]),(30,1));b=y*1.1
    beta,info=fit(y,b,np.ones((*y.shape,1)),np.arange(30));assert beta[0]<0 and info['accepted']
    bases={o:baseline(o) for o in ORIGINS};rows=[]
    for arm in ARMS:
        fs={o:features(d,o,b,arm) for o,b in bases.items()};predictions={k:{} for k in ['unfiltered','blocked_guard']};records=[]
        for o,b in bases.items():
            ys=[];bs=[];xs=[];ts=[];leads=[]
            for s in ORIGINS:
                if s>=o:continue
                n=min(289,o-s);ys.append(d.values[s:s+n]);bs.append(bases[s][:n]);xs.append(fs[s][:n]);ts.extend(range(s,s+n));leads.extend(range(n))
            if not ts:
                for k in predictions:predictions[k][o]=b.copy()
                records.append(dict(origin=o,last_label=None));continue
            y=np.concatenate(ys);bb=np.concatenate(bs);x=np.concatenate(xs);times=np.array(ts);unique=np.unique(times)
            beta,info=fit(y,bb,x,times);cut=unique[-min(144,len(unique)//3)];train=times<cut;valid=~train
            inner,inner_info=fit(y[train],bb[train],x[train],times[train]);review=[]
            for shrink in [.5,1.]:
                pp=bb[valid]*(1+np.einsum('tck,k->tc',x[valid],inner*shrink));r=ratio(y[valid],bb[valid],pp,times[valid])
                review.append(dict(shrink=shrink,ratios=r.tolist(),accepted=bool(r.mean()<1 and (r<1).sum()>=4 and r.max()<=1.005)))
            choices=[r for r in review if r['accepted']];amount=min(choices,key=lambda r:np.mean(r['ratios']))['shrink'] if choices else 0.
            delta=np.einsum('tck,k->tc',fs[o],beta);delta[~np.isin(np.arange(289),leads)]=0
            predictions['unfiltered'][o]=b*(1+delta);predictions['blocked_guard'][o]=b*(1+amount*delta)
            records.append(dict(origin=o,last_label=int(times.max()),beta=beta.tolist(),full_solver=info,inner_solver=inner_info,
                inner_train_end=int(times[train].max()),inner_validation_start=int(cut),reviews=review,shrink=amount))
            assert times[train].max()<cut<=times.max()<o
        for mode in predictions:rows.append(save(f'bias/{arm}_{mode}',predictions[mode],records=records))
    write(out/'result.json',dict(rows=rows,synthetic_direction_check=True))

if __name__=='__main__':main()
