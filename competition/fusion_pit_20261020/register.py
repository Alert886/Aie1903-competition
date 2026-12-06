"""Post-RACE exploration registration; no new DEV score is read here."""
import sys,time
import numpy as np
import pit_core as p
from pit_fit import Score

def checks():
    q=np.broadcast_to(np.arange(1,10.)[:,None]*100,(9,51))
    y=np.linspace(10,1000,51)
    u=p.pit(q,y);assert (np.diff(u)>=0).all() and u.min()>=.1 and u.max()<=.9
    flat=np.full((9,3),4.)
    np.testing.assert_allclose(p.pit(flat,np.array([3.,4.,5.])),[.1,.5,.9],rtol=0,atol=1e-14)
    prior=p.inverse(q,np.broadcast_to(p.PRIOR[:,None],(99,51)));w=np.ones_like(prior)/99
    errors=[]
    for mape in [False,True]:
        a=p.point(prior,w,mape);b=p.point(np.concatenate([prior,prior]),np.concatenate([.5*w,.5*w]),mape)
        errors.append(float(abs(a-b).max()));np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
    events=np.array([[1,1,1],[2,2,2],[2,2,2]])
    weights=p.inverse_multiplicity(events)
    assert np.array_equal(weights,np.array([[1.,1,1],[.5,.5,.5],[.5,.5,.5]]))
    sample=np.array([[10.,10,10],[20.,20,20],[20.,20,20]])
    for mape in [False,True]:
        np.testing.assert_array_equal(p.point(sample,weights,mape),p.point(sample[:2],np.ones((2,3)),mape))
    for o in [576,*p.DEV,1152,1439,1728]:
        for m in p.memory_origins(o):
            assert m+288<o
            ix=(o-m+np.arange(289))%288
            assert ix[-1]==ix[0] and (m+ix<o).all()
    rng=np.random.default_rng(42);y=rng.uniform(1e4,2e6,(3,289,217));b=y*rng.uniform(.7,1.3,y.shape)
    d=np.stack([np.clip(rng.normal(0,1e5,y.shape),-.5*b,.5*b),b],-1)
    score=Score(synthetic=(b,d,y));x=np.array([.012345,.0001234]);v,j=score.calc(x);grad=[]
    for k in range(2):
        step=np.eye(2)[k]*1e-7;err=float(abs((score.calc(x+step)[0]-score.calc(x-step)[0])/2e-7-j[...,k]).max())
        assert err<.001;grad.append(err)
    for i,pred in enumerate(score.predictions(x).values()):
        ref=p.ev.metrics(y[i],b[i]);val=p.ev.metrics(y[i],pred)
        np.testing.assert_allclose(v[i],[val[k]/ref[k] for k in p.ev.KEYS],rtol=0,atol=1e-11)
    return dict(passed=True,synthetic_only=True,uniform_PIT_prior_max_abs=errors,flat_quantile_midrank=True,
        monotone_CDF=True,inverse_multiplicity_event_mass=True,duplicate_records_mass_invariant=True,
        same_prior_and_calibrated_point_decision=True,clock289=True,mature_labels=True,gradient_max_abs=grad)

def main():
    result=checks();p.ev.verify_baseline()
    paths=[p.OLD/n for n in ['protocol.json','source_registration.json','race_core.py','runs/native_verification.json','runs/frozen.json']]
    origins=sorted(set(p.DEV)|{m for o in p.DEV for m in p.memory_origins(o)})
    paths += [p.OLD/'runs/native'/f'{o}.{suffix}' for o in origins for suffix in ['npy','json']]
    paths += [p.OLD/'runs/neighbors'/f'{o}.json' for o in p.DEV]
    p.write(p.ROOT/'protocol.json',dict(created_unix=time.time(),data=p.ev.Data().fingerprint,
        objective_reference=p.G.relative_to(p.P).as_posix(),baseline_registration_sha256=p.sha(p.ev.R/'baseline_registration.json'),
        development=p.DEV,confirmation=p.CONF,final=1728,methods=p.METHODS,eligible_methods=p.MAIN,
        fits=42,protected_subsets=p.EXCLUDES,ratio_tolerance=p.TOL,
        inputs={f.relative_to(p.P).as_posix():p.sha(f) for f in paths},
        motivation='New exploration after residual-consensus48fits empty freeze. Recalibrate conditional probability ranks rather than averaging residual levels.',
        native='Reuse only same frozen c256 Toto1B nine quantiles, strict MATH generated and checked in RACE. Per-step quantiles sorted and each supported outcome projected to at least1 (positive count support).',
        retrieval='Reuse original joint context+forecast nearest60 before MAD; never discard error-tail neighbors. No new K or descriptor selection.',
        maturity='Every memory m=256+64k has m+289<=queryorigin, allcells. Clock index (queryorigin-m+h)%288; h288 repeats phase0.',
        PIT='Model central CDF via monotone interpolation of q.1..q.9. Equal quantile values get midrank. Outside modeled range u clipped to [.1,.9]. This cannot identify tails or guarantee unconditional/conditional coverage.',
        duplicate_weight='For EACH query horizon independently, each selected record weight1/count(absolute historical timestamp,cell). Normalize over chosen records. Equal observed events get equal total mass even when forecast origins overlap.',
        pseudo_distribution='Map mature u values through QUERY native quantile inverse. Mix empirical mass0.5 with99 equally weighted uniform ranks linspace(.1,.9,99) mass0.5. No label-selected shrinkage.',
        point='Both prior and calibrated use identical lower weighted median. For MAPE multiply mass by1/value; values are already>=1. Weighted absolute risk, not analytic optimum for five-metric mixture.',
        controls='Global all mature records and seed42+queryorigin shuffled neighbor-source mapping, each with median/MAPE. Calibration-only6. Controls diagnostic only; report if equal or better than local.',
        increment='d=clip(g/(g+1e6)*(calibrated_point-UNCALIBRATED_SAME_DECISION_POINT),-.5g,.5g). p=g+alpha*d+cal*g. This adds calibration increment, never the weak c256 whole prediction.',
        optimizer='SLSQP zero initial, analytic gradient, maxiter300 ftol1e-11; alpha[0,.6],cal+/-0.005; mean15DEV ratios+.001alpha^2+.01cal^2. p>=.695g. Calibration-only same penalty.',
        constraints='Each DEV metric ratio<=1.02; protected all5/each4 means<=1. Feasibility tolerance1e-8. No additional .01% margin.',
        selection='Only two local methods eligible; actual>=4metricmeans,mean reduction,majoritywindows and2%guard. Finite bounded feasible rows eligible regardless optimizer status (status explicit). Prefer5means,round(gain,7)descending,coefficientnorm,name;freeze<=2distinct. No CONF until global freeze.',
        exposure='All windows historically viewed, overlapping. Protocol follows seen RACE DEV failure; independent next mechanism, not independent blind validation.',
        sources=[dict(url='https://arxiv.org/abs/2608.06748',role='Empirical predictive distributions/PIT principle, not reproduction'),
                 dict(url='https://arxiv.org/abs/1605.02541',role='MAPE as outcome-inverse-weighted absolute loss')]))
    sources=[p.ROOT/n for n in ['pit_core.py','pit_fit.py','register.py']]+[p.ev.R/'evaluation.py',p.ev.R/'baseline_registration.json',p.P/'lstm_scratch/lstm_lab/core.py']
    p.write(p.ROOT/'source_registration.json',dict(protocol_sha256=p.sha(p.ROOT/'protocol.json'),
        sources={f.relative_to(p.P).as_posix():p.sha(f) for f in sources}))
    p.write(p.ROOT/'cpu_verification.json',dict(**result,source_registration_sha256=p.sha(p.ROOT/'source_registration.json')))
    p.write(p.ROOT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__,GPU=False))
    print('PIT_REGISTERED',p.sha(p.ROOT/'protocol.json'),p.sha(p.ROOT/'source_registration.json'),flush=True)

if __name__=='__main__':main()
