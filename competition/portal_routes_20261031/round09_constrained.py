"""Ten-coefficient gate: directly constrained optimization of official risks.

Unlike a penalty-trained network, this solver must satisfy every fitted metric
constraint before a correction is accepted. This does NOT guarantee future risk.
"""
from round09_gate import *
import torch
from scipy.optimize import minimize

def basis(a,quantiles=False):
    return correction_basis(a,quantiles)

def solve(y,b,z,times,groups,robust,minimax=False):
    dimension=z.shape[-1]
    tensor=lambda a:torch.tensor(a,device='cuda',dtype=torch.float64)
    _,ix,cnt=np.unique(times,return_inverse=True,return_counts=True);w=1/cnt[ix]
    masks=[np.ones_like(y,dtype=bool),y>0,y>=1e4,y>=1e5]
    yy=tensor(y);bb=tensor(b);zz=tensor(z);ww=tensor(w[:,None])*torch.ones_like(yy)
    def values_and_jac(beta,select):
        p=bb+(zz*tensor(beta)).sum(-1);e=p-yy;sg=e.sign();ae=e.abs();weight=ww*select[:,None]
        den=weight.sum();mae=(weight*ae).sum()/den
        mse=(weight*e.square()).sum()/den;rmse=mse.sqrt()
        vals=[mae,rmse];grads=[torch.einsum('tc,tck->k',weight*sg,zz)/den,torch.einsum('tc,tck->k',weight*e,zz)/(den*rmse)]
        for mask in masks[1:]:
            v=weight*tensor(mask);n=v.sum().clamp_min(1);inv=yy.clamp_min(1e-6)
            vals.append(100*(v*ae/inv).sum()/n);grads.append(100*torch.einsum('tc,tck->k',v*sg/inv,zz)/n)
        return torch.stack(vals).cpu().numpy(),torch.stack(grads).cpu().numpy()
    selections=[torch.ones(len(y),device='cuda',dtype=torch.float64)]
    if robust:selections += [tensor((groups==g).astype(float)) for g in np.unique(groups)]
    scales=[values_and_jac(np.zeros(dimension),s)[0].clip(1e-12) for s in selections]
    cache={}
    def calc(beta):
        key=tuple(beta)
        if cache.get('key')!=key:
            vj=[values_and_jac(beta,s) for s in selections]
            cache.update(key=key,v=np.concatenate([v/scale for (v,j),scale in zip(vj,scales)]),j=np.concatenate([j/scale[:,None] for (v,j),scale in zip(vj,scales)]))
        return cache['v'],cache['j']
    # Absolute metric ratios all constrained. Objective favours MAPE while
    # still rewarding improvements in each of the other risks.
    objective=np.array([.1,.1,1.,.1,.1])
    f=lambda x:float(calc(x)[0][:5]@objective+.0005*np.dot(x,x))
    jac=lambda x:objective@calc(x)[1][:5]+.001*x
    constraints=[dict(type='ineq',fun=lambda x:1-calc(x)[0],jac=lambda x:-calc(x)[1]),
        dict(type='ineq',fun=lambda x:.75-x[6:].sum(),jac=lambda x:np.array([0.]*6+[-1.]*(dimension-6)))]
    bounds=[(-1,2)]*6+[(0,.75)]*(dimension-6)
    if minimax:
        # Epigraph of the worst normalized risk; prevents a large MAPE gain
        # from dominating tiny losses/gains in the other four metrics.
        mm_constraints=[dict(type='ineq',fun=lambda x:x[-1]-calc(x[:-1])[0],
            jac=lambda x:np.column_stack([-calc(x[:-1])[1],np.ones(len(calc(x[:-1])[0]))])),
            dict(type='ineq',fun=lambda x:.75-x[6:-1].sum(),jac=lambda x:np.array([0.]*6+[-1.]*(dimension-6)+[0.]))]
        result=minimize(lambda x:x[-1]+1e-6*np.dot(x[:-1],x[:-1]),np.r_[np.zeros(dimension),1.],
            jac=lambda x:np.r_[2e-6*x[:-1],1.],method='SLSQP',bounds=bounds+[(0,1)],
            constraints=mm_constraints,options=dict(maxiter=250,ftol=1e-10))
        solution=result.x[:-1]
    else:
        result=minimize(f,np.zeros(dimension),jac=jac,method='SLSQP',bounds=bounds,
            constraints=constraints,options=dict(maxiter=150,ftol=1e-9));solution=result.x
    ratios=calc(solution)[0];feasible=bool(ratios.max()<=1.00001 and solution[6:].sum()<=.750001)
    beta=solution if feasible else np.zeros(dimension)
    return beta,dict(success=bool(result.success),message=result.message,iterations=int(result.nit),feasible=feasible,fit_ratios=ratios.tolist(),beta=beta.tolist())

def main(robust,quantiles=False,minimax=False):
    torch.set_num_threads(4);d=Data();arrays={o:load(o) for o in ALL};zz={o:basis(a,quantiles) for o,a in arrays.items()}
    name=('constrained_robust' if robust else 'constrained_pooled')+('_quantiles' if quantiles else '')+('_minimax' if minimax else '');folder=OUT/name;folder.mkdir(exist_ok=True);ps={};rows=[]
    for o in ALL:
        prev=[s for s in ORIGINS if s<o]
        if not prev:ps[o]=arrays[o]['b'];rows.append(dict(origin=o,fit=False));continue
        ys=[];bs=[];zs=[];times=[];groups=[];leads=[]
        for s in prev:
            n=min(289,o-s);ys.append(d.values[s:s+n]);bs.append(arrays[s]['b'][:n]);zs.append(zz[s][:n]);times.extend(range(s,s+n));groups.extend([s]*n);leads.extend(range(n))
        beta,info=solve(np.concatenate(ys),np.concatenate(bs),np.concatenate(zs),np.array(times),np.array(groups),robust,minimax)
        p=arrays[o]['b']+(zz[o]*beta).sum(-1);support=np.isin(np.arange(289),leads);p[~support]=arrays[o]['b'][~support]
        assert np.isfinite(p).all() and (p>=-1e-5).all();p=p.clip(0)
        ps[o]=p;rows.append(dict(origin=o,last_fit_label=max(times),**info));print('CONSTRAINED09',name,o,info,flush=True)
    variants=[]
    for shrink in [1,.5,.25]:
        sub=folder/f'shrink{shrink}';sub.mkdir(exist_ok=True);cur={o:arrays[o]['b']+shrink*(ps[o]-arrays[o]['b']) for o in ALL}
        for o,p in cur.items():np.save(sub/f'prediction_{o}.npy',p)
        row=dict(shrink=shrink,**assess(cur));write(sub/'result.json',row);variants.append(row)
    write(folder/'result.json',dict(records=rows,variants=variants,source=sha(__file__),exposed_history=True))
    print('CONSTRAINED_RESULT09',name,[(r['shrink'],r['comparison']) for r in variants],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--robust',action='store_true');p.add_argument('--quantiles',action='store_true');p.add_argument('--minimax',action='store_true');a=p.parse_args();main(a.robust,a.quantiles,a.minimax)
