"""Compare separate branch fits, then joint fusion under mature-only labels."""
from scipy.optimize import minimize
from round05_protocol import *

def metric_function(y,b,d,weights):
    w=np.broadcast_to(weights[:,None],b.shape);den=w.sum();m=d.shape[-1]
    def evaluate_weights(beta):
        error=b+np.einsum('tck,k->tc',d,beta)-y
        absolute=np.abs(error);sign=np.sign(error);rmse=np.sqrt((w*error**2).sum()/den)
        scores=[(w*absolute).sum()/den,rmse]
        gradients=[np.einsum('tc,tck->k',w*sign,d)/den,np.einsum('tc,tck->k',w*error,d)/(den*max(rmse,1e-12))]
        for mask in [y>0,y>=THRESHOLDS[0],y>=THRESHOLDS[1]]:
            weight=w*mask/np.maximum(y,1e-12)*100/max((w*mask).sum(),1)
            scores.append((weight*absolute).sum());gradients.append(np.einsum('tc,tck->k',weight*sign,d))
        return np.array(scores),np.array(gradients)
    reference=evaluate_weights(np.zeros(m))[0];active=reference>1e-12
    def normalized(beta):
        v,g=evaluate_weights(beta);return v[active]/reference[active],g[active]/reference[active,None]
    return normalized

def fit(y,b,d,weights,mode):
    m=d.shape[-1];measure=metric_function(y,b,d,weights)
    if mode=='mean_guard':
        def objective(beta):
            s,g=measure(beta);return s.mean()+.1*np.dot(beta,beta),g.mean(0)+.2*beta
        solution=minimize(objective,np.zeros(m),jac=True,method='SLSQP',bounds=[(0,.25)]*m,
            constraints=[dict(type='ineq',fun=lambda x:.25-x.sum(),jac=lambda x:-np.ones(m)),
                         dict(type='ineq',fun=lambda x:1.002-measure(x)[0],jac=lambda x:-measure(x)[1])],
            options=dict(maxiter=250,ftol=1e-11))
        beta=solution.x;limit=1.002
    else:
        def objective(x):return x[-1]+.1*np.dot(x[:-1],x[:-1]),np.r_[.2*x[:-1],1.]
        solution=minimize(objective,np.r_[np.zeros(m),1.],jac=True,method='SLSQP',bounds=[(0,.25)]*m+[(0,2)],
            constraints=[dict(type='ineq',fun=lambda x:.25-x[:-1].sum(),jac=lambda x:np.r_[-np.ones(m),0.]),
                         dict(type='ineq',fun=lambda x:x[-1]-measure(x[:-1])[0],jac=lambda x:np.column_stack([-measure(x[:-1])[1],np.ones(len(measure(x[:-1])[0]))]))],
            options=dict(maxiter=250,ftol=1e-11))
        beta=solution.x[:-1];limit=1.
    ratios=measure(beta)[0]
    accepted=bool(solution.success and solution.fun<=1+1e-8 and beta.sum()<=.250001 and ratios.max()<=limit+1e-6)
    return beta if accepted else np.zeros(m),dict(solver_success=bool(solution.success),accepted=accepted,
        objective=float(solution.fun),worst_training_ratio=float(ratios.max()),message=str(solution.message))

def checks():
    y=np.tile(np.array([1.,THRESHOLDS[0]*2,THRESHOLDS[1]*2,THRESHOLDS[1]*10]),(8,1))
    b=1.1*y;d=np.stack([-.1*y,.1*y],-1);w=np.ones(8)
    measure=metric_function(y,b,d,w);beta=np.array([.1,.05]);values,gradient=measure(beta)
    for j in range(2):
        change=np.eye(2)[j]*1e-5;numerical=(measure(beta+change)[0]-measure(beta-change)[0])/2e-5
        np.testing.assert_allclose(numerical,gradient[:,j],rtol=1e-5,atol=1e-6)
    for mode in ['mean_guard','minimax']:
        beta,info=fit(y,b,d,w,mode);assert info['accepted'] and beta[0]>.2 and beta[1]<1e-4,(beta,info)

def members(branch):
    hybrid=[('hybrid',f'{f}_{t}') for f in ['chronos','timesfm'] for t in ['raw','log1p']]
    pure=[('pure',n) for n in ['point_log_500_point','quantile_log_500_risk','quantile_sqrt_500_risk']]
    return hybrid if branch=='hybrid' else pure if branch=='pure' else hybrid+pure

def run(branch,mode):
    d=Data();folder=OUT/'fusion'/f'{branch}_{mode}';folder.mkdir(parents=True,exist_ok=True)
    names=members(branch);bases={o:baseline(o) for o in ORIGINS};directions={}
    for o,b in bases.items():
        ds=[]
        for source,name in names:
            if source=='hybrid':delta=np.load(OUT/'hybrid'/name/f'direction_{o}.npy')
            else:delta=np.clip(np.load(OUT/'pure/ensemble'/name/f'pure_{o}.npy')-b,-.25*b,.25*b)
            ds.append(delta)
        directions[o]=np.stack(ds,axis=-1)
    predictions={};records=[]
    for o in ORIGINS:
        previous=[s for s in ORIGINS if s<o]
        if not previous:predictions[o]=bases[o];info=dict(weights=[0.]*len(names),max_label=None)
        else:
            ys=[];bs=[];ds=[];times=[];support=[]
            for s in previous:
                n=min(289,o-s);ys.append(d.values[s:s+n]);bs.append(bases[s][:n]);ds.append(directions[s][:n]);times.extend(range(s,s+n));support.extend(range(n))
            ts=np.array(times);unique,counts=np.unique(ts,return_counts=True);w=1/counts[np.searchsorted(unique,ts)]
            beta,solver=fit(np.concatenate(ys),np.concatenate(bs),np.concatenate(ds),w,mode)
            change=directions[o]@beta;change[~np.isin(np.arange(289),support)]=0
            predictions[o]=bases[o]+change;info=dict(weights=beta.tolist(),max_label=int(ts.max()),**solver)
            assert ts.max()<o
        np.save(folder/f'prediction_{o}.npy',predictions[o]);records.append(dict(origin=o,**info))
    report=dict(**result(predictions),branch=branch,mode=mode,members=names,records=records)
    write(folder/'result.json',report)
    if report['qualifies']:csv(d,predictions[1728],folder/f'{TRACK}_{branch}_{mode}_candidate.csv')
    print('FUSION05',TRACK,branch,mode,report['comparison'],flush=True)
    return report

def main():
    register();checks()
    reg=dict(source=sha(__file__),protocol=sha(OUT/'protocol.json'),branches=['hybrid','pure','joint'],
        modes=['mean_guard','minimax'],weight_sum_cap=.25,L2=.1,mean_training_metric_cap=1.002,
        pure_checkpoints_fixed=500,coefficient_fitting='past visible labels only; overlap deduplicated; unknown leads unchanged',exposed_history=True)
    path=OUT/'fusion/registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    rows=[run(branch,mode) for branch in reg['branches'] for mode in reg['modes']]
    write(OUT/'fusion/result.json',dict(rows=rows,gradient_and_optimizer_checks=True))

if __name__=='__main__':main()
