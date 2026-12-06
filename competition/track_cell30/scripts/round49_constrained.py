"""Anchored expert mixtures with hard historical risk constraints and causal policy choice."""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round48_fit import load_quantiles
from round41_fit import at_quantile, integral

OUT=ROOT.parent/'round49_cell30_constrained_mixture_20261104'
POLICIES=('global','flow')
CAP=.50
REG=.01


def register():
    assert not (OUT/'plan.json').exists()
    old=read(R48/'plan.json')
    write(OUT/'plan.json',dict(
        hypothesis='R48 traded absolute error for percentage loss. Enforce all five risks separately on each complete historical day while learning a bounded convex expert mixture.',
        reference='unchanged R48 R45_style_causal_rebuild',origins=list(ORIGINS),outer=list(OUTER),
        reference_hashes={str(o):sha(R48/f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        experts=old['expert_pool'],policies=list(POLICIES),primary='causal_selected',
        correction_cap=CAP,regularization=REG,anchor='nonnegative expert coefficients; sum<=0.5 per partition; residual clip +/-0.5*reference => output change <=0.25*reference',
        constraints='each of five metrics <= reference on EACH complete training block; exclude destination cell group; infeasible/failed solver returns reference',
        shrinkage='multiply correction by number_of_mature_blocks/(number_of_mature_blocks+1)',
        selection='global default; flow chosen only if >=4 pooled metrics improve versus global on completed disjoint past policy forecasts, majority past blocks >=4 improvements, no ratio>1.02; never score current/future labels',
        hypothesis_fixed_before_scores=True,no_outer_coefficient_tuning=True,all_history_previously_exposed=True,
        target_mean_ratio=.99,min_improved_metrics=4,min_four_metric_winning_blocks=2,max_single_metric_ratio=1.02,
        chronological=True,weekend_validation=False,automatic_submission=False))
    print('REGISTERED',OUT)


def load_pool(plan):
    old=read(R48/'plan.json');pool={};base={};prefix={}
    for item in old['origins']:
        o=item['origin'];path=R48/f'prefix_{o}.csv';assert sha(path)==item['sha256']
        y=pd.read_csv(path).iloc[:,1:].to_numpy(float);assert y.shape==(o,30);prefix[o]=y
        path=R48/f'predictions/{o}/R45_style_causal_rebuild.npy';assert sha(path)==plan['reference_hashes'][str(o)]
        base[o]=np.load(path);experts={}
        for model in old['foundations']:
            for transform in old['transforms']:
                q,levels=load_quantiles(model,transform,o,item['sha256'])
                experts[f'{model}_{transform}_median']=at_quantile(q,levels,.5)
                if model in ('timestral','t0gamma') and transform=='raw':experts[f'{model}_raw_integral']=integral(q,levels)
        for family in ('simple','legacy_multiscale'):
            experts[f'lstm_{family}']=np.mean([np.load(R48/f'gpu/neural/{family}/s{s}/{o}/prediction.npy') for s in old['neural_seeds']],axis=0)
        experts['clock_mean']=np.stack([y[np.arange(o)%288==(o+h)%288].mean(0) for h in range(H)])
        pool[o]=np.stack([experts[n] for n in plan['experts']],-1)
    return prefix,base,pool


def design(base,experts,policy):
    if policy=='global':g=np.ones((*base.shape,1))
    else:
        a=base/(base+3e5);b=base/(base+1e6);g=np.stack([1-a,a-b,b],-1)
    delta=np.clip(experts-base[...,None],-CAP*base[...,None],CAP*base[...,None])/1e6
    return (g[...,None]*delta[...,None,:]).reshape(*base.shape,-1)


def risk_and_gradient(y,b,d,w):
    error=b+d@w-y;absolute=abs(error);sign=np.sign(error);n=len(y)
    rmse=np.sqrt(np.mean(error**2)+1e-24)
    values=[absolute.mean(),rmse];grads=[sign@d/n,error@d/(n*rmse)]
    for threshold in (0,.3,1.):
        mask=y>0 if threshold==0 else y>=threshold
        assert mask.any()
        values.append(np.mean(absolute[mask]/y[mask]))
        grads.append((sign[mask]/y[mask])@d[mask]/mask.sum())
    return np.array(values),np.stack(grads)


def fit(blocks,k):
    dim=blocks[0][2].shape[-1];groups=dim//k
    zero=np.zeros(dim);scales=[risk_and_gradient(y,b,d,zero)[0].clip(1e-12) for y,b,d in blocks]
    def risks(w):
        v=[];j=[]
        for (y,b,d),s in zip(blocks,scales):
            a,g=risk_and_gradient(y,b,d,w);v.append(a/s);j.append(g/s[:,None])
        return np.array(v),np.array(j)
    def objective(w):
        v,j=risks(w);return v.mean()+REG*np.dot(w,w),j.mean((0,1))+2*REG*w
    sums=np.zeros((groups,dim))
    for g in range(groups):sums[g,g*k:(g+1)*k]=1
    def constraint(w):return np.r_[.5-sums@w,1-risks(w)[0].ravel()]
    def jac(w):return np.concatenate([-sums,-risks(w)[1].reshape(-1,dim)])
    sol=minimize(objective,zero,jac=True,method='SLSQP',bounds=[(0,.5)]*dim,
        constraints=[dict(type='ineq',fun=constraint,jac=jac)],options=dict(maxiter=180,ftol=1e-9))
    feasible=bool(np.isfinite(sol.x).all() and constraint(sol.x).min()>=-1e-7)
    accepted=bool(sol.success and feasible)
    weights=sol.x if accepted else zero
    return weights,dict(accepted=accepted,solver_success=bool(sol.success),message=str(sol.message),
        iterations=int(sol.nit),constraint_min=float(constraint(weights).min()),training_ratios=risks(weights)[0].tolist())


def choose(origin,y,predictions):
    prior=mature(origin)
    # Exclude cold-start rows where both policies were necessarily identical.
    usable=[s for s in prior if mature(s)]
    if not usable:return 'global',dict(reason='no_completed_policy_validation',origins=usable)
    truth=np.concatenate([y[s:s+H] for s in usable])
    b=metrics(truth,np.concatenate([predictions['global'][s] for s in usable]))
    v=metrics(truth,np.concatenate([predictions['flow'][s] for s in usable]))
    counts=[int((metrics(y[s:s+H],predictions['flow'][s])<metrics(y[s:s+H],predictions['global'][s])).sum()) for s in usable]
    accept=bool((v<b).sum()>=4 and sum(c>=4 for c in counts)>len(counts)/2 and max(v/b)<=1.02)
    return ('flow' if accept else 'global'),dict(origins=usable,improved_metrics=int((v<b).sum()),block_improvements=counts,
        baseline=b.tolist(),flow=v.tolist(),last_label=max(usable)+H-1)


def train():
    assert not (OUT/'frozen.json').exists()
    plan=read(OUT/'plan.json');prefix,base,pool=load_pool(plan)
    predictions={n:{} for n in [*POLICIES,'causal_selected']};records=[];hashes={};designs={}
    for o in ORIGINS:
        y=prefix[o];prior=mature(o);record=dict(origin=o,mature=prior,models={})
        for policy in POLICIES:
            d=design(base[o],pool[o],policy);designs[policy,o]=d;p=base[o].copy();groups=[]
            for group in range(5) if prior else []:
                dest=np.arange(30)%5==group;tr=~dest
                blocks=[(y[s:s+H,tr].ravel()/1e6,base[s][:,tr].ravel()/1e6,designs[policy,s][:,tr].reshape(-1,d.shape[-1])) for s in prior]
                w,info=fit(blocks,pool[o].shape[-1]);shrink=len(prior)/(len(prior)+1)
                p[:,dest]+=1e6*shrink*(d[:,dest]@w)
                groups.append(dict(excluded_cells=np.flatnonzero(dest).tolist(),weights=w.tolist(),shrink=shrink,**info))
            assert np.isfinite(p).all() and (p>=0).all()
            assert np.max(abs(p-base[o])/np.maximum(base[o],1.))<=.25+1e-7
            predictions[policy][o]=p;record['models'][policy]=groups
        chosen,selection=choose(o,y,predictions);predictions['causal_selected'][o]=predictions[chosen][o].copy()
        record.update(chosen=chosen,selection=selection)
        folder=OUT/f'predictions/{o}';folder.mkdir(parents=True,exist_ok=True)
        for n in predictions:
            np.save(folder/f'{n}.npy',predictions[n][o]);hashes[f'{o}/{n}']=sha(folder/f'{n}.npy')
        write(folder/'fit.json',record);records.append(record)
        print('FROZEN',o,chosen,flush=True)
    write(OUT/'frozen.json',dict(records=records,prediction_hashes=hashes,outer_scored=False,automatic_submission=False))


def score():
    assert not (OUT/'evaluation.json').exists()
    plan=read(OUT/'plan.json');frozen=read(OUT/'frozen.json')
    # Scoring is separate from causal training and cannot modify coefficients.
    y=pd.read_csv(ROOT/'data/cell30/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    truth=np.concatenate([y[o:o+H] for o in OUTER]);base={o:np.load(R48/f'predictions/{o}/R45_style_causal_rebuild.npy') for o in OUTER}
    baseline=metrics(truth,np.concatenate([base[o] for o in OUTER]));rows=[];blocks=[];comparisons=[]
    for n in ['reference',*POLICIES,'causal_selected']:
        ps={}
        for o in OUTER:
            if n=='reference':ps[o]=base[o]
            else:
                path=OUT/f'predictions/{o}/{n}.npy';assert sha(path)==frozen['prediction_hashes'][f'{o}/{n}'];ps[o]=np.load(path)
        v=metrics(truth,np.concatenate([ps[o] for o in OUTER]));rows.append(dict(model=n,**dict(zip(METRICS,v))))
        counts=[]
        for o in OUTER:
            s=metrics(y[o:o+H],ps[o]);counts.append(int((s<metrics(y[o:o+H],base[o])).sum()))
            blocks.append(dict(model=n,origin=o,**dict(zip(METRICS,s))))
        ratios=v/baseline;accept=bool((v<baseline).sum()>=4 and sum(c>=4 for c in counts)>=2 and max(ratios)<=1.02)
        comparisons.append(dict(model=n,mean_ratio=float(ratios.mean()),improved_metrics=int((v<baseline).sum()),blocks=counts,
            qualifies=accept,reaches_target=bool(accept and ratios.mean()<=.99)))
    pd.DataFrame(rows).to_csv(OUT/'pooled_metrics.csv',index=False);pd.DataFrame(blocks).to_csv(OUT/'fold_metrics.csv',index=False)
    write(OUT/'evaluation.json',dict(pooled=rows,comparisons=comparisons,primary=comparisons[-1],automatic_submission=False))
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','fit','score']);a=p.parse_args()
    {'plan':register,'fit':train,'score':score}[a.stage]()
