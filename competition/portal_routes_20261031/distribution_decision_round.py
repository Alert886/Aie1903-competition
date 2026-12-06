"""Approximate a five-metric Bayes decision from fixed expert quantiles.

All normalization/mask frequencies come from a training prefix. Uses a quadratic
surrogate for global RMSE, so it is not an exact optimum of the official metric.
"""
from common import *

ORIGINS=[576,720,864,1008,1152,1439,1728]

def root(samples,weights,curvature):
    low=samples.min(0).copy();high=samples.max(0).copy();mean=samples.mean(0)
    for _ in range(48):
        mid=(low+high)/2
        gradient=(weights*np.sign(mid[None]-samples)).mean(0)+curvature*(mid-mean)
        low=np.where(gradient<0,mid,low);high=np.where(gradient>=0,mid,high)
    return (low+high)/2

def prefix_scales(prefix):
    assert len(prefix)>288
    z=np.log1p(prefix);pred=[]
    for t in range(288,len(prefix)):
        ids=np.arange(t-288,-1,-288);pred.append(np.expm1(z[ids].mean(0)))
    y=prefix[288:];scale=metrics(y,np.array(pred))
    return scale,[float((y>0).mean()),float((y>=THRESHOLDS[0]).mean()),float((y>=THRESHOLDS[1]).mean())]

def decision(quantiles,scales,frequency):
    weights=np.full_like(quantiles,1/max(scales['MAE'],1e-12))
    masks=[quantiles>0,quantiles>=THRESHOLDS[0],quantiles>=THRESHOLDS[1]]
    for key,mask,f in zip(KEYS[2:],masks,frequency):
        if f>0:weights+=100*mask/(np.maximum(quantiles,1e-6)*f*max(scales[key],1e-12))
    return root(quantiles,weights,1/max(scales['RMSE']**2,1e-12))

def main():
    d=Data();out=RUN/'distribution_decision_20261101'
    path=out/'registration.json'
    reg=dict(source=sha(__file__),quantile_quadrature='equal weights at q10 through q90; tails truncated',
        point_objective='MAE + quadratic RMSE surrogate + three masked relative absolute errors',
        normalization='training-prefix causal seasonal errors and observed mask frequencies',
        expert_weight=.25,correction_clip=.25,uncertainty_shrink=True,exposed_history=True,
        reference_paper='https://arxiv.org/abs/0912.0902',official_scores_used_in_fitting=False)
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    # Check the scalar decision solver on known mean/median solutions.
    example=np.array([1.,2.,9.])[:,None,None]
    np.testing.assert_allclose(root(example,np.zeros_like(example),1),4.,atol=1e-10)
    np.testing.assert_allclose(root(example,np.ones_like(example),0),2.,atol=1e-10)
    records=[];scores=[];refs=[]
    for o in ORIGINS:
        b=np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy')
        q=np.load(RUN/'toto25b_fixed_20261101'/f'quantiles_{o}.npy')
        scale,frequency=prefix_scales(d.values[:o].copy())
        expert=decision(q,scale,frequency)
        reliability=1/(1+np.maximum(q[6]-q[2],0)/np.maximum(b,THRESHOLDS[0]))
        p=np.maximum(b+.25*reliability*np.clip(expert-b,-.25*b,.25*b),0)
        np.save(out/f'prediction_{o}.npy',p)
        records.append(dict(origin=o,last_fit_label=o-1,scales=scale,frequencies=frequency))
        if o<1728:scores.append(evaluate(d,o,p));refs.append(evaluate(d,o,b))
    r=compare(scores,refs);valid=qualifies(r,6)
    replay=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
    result=dict(comparison=r,records=records,solver_checks=True,qualifies_vs_rebuilt=valid,
        reference_reproduced=replay,qualifies_historical=valid and replay,
        warning='Approximate distribution decision; quantile calibration and historical generalization remain uncertain.')
    write(out/'result.json',result)
    if valid:csv(d,p,out/f'{TRACK}_distribution_decision_research.csv')
    print('DISTRIBUTION_DECISION',TRACK,r,flush=True)

if __name__=='__main__':main()
