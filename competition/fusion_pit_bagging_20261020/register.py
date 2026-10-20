"""Fixed post-DEV bagging hypothesis, without changing the prior empty freeze."""
import sys,time,importlib.util
import numpy as np
import bag_core as b
from bag_fit import Score

def checks():
    spec=importlib.util.spec_from_file_location('original_pit_checks',b.PIT/'register.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    previous=module.checks()
    for n,o in [(217,576),(651,720),(1085,864)]:
        a=b.banks(n,o);np.testing.assert_array_equal(a,b.banks(n,o))
        assert a.shape==(5,217,60) and a.min()>=0 and a.max()<n
        assert all(len(np.unique(row))==60 for row in a.reshape(-1,60))
        assert all(not np.array_equal(a[0],a[i]) for i in range(1,5))
    events=np.tile(np.array([[1,2,3],[2,3,4],[1,2,3]]),(5,1))
    ww=b.base.inverse_multiplicity(events)
    for h in range(3):
        for event in np.unique(events[:,h]):assert abs(ww[events[:,h]==event,h].sum()-1)<1e-14
    rng=np.random.default_rng(42);y=rng.uniform(1e4,2e6,(3,289,217));g=y*rng.uniform(.7,1.3,y.shape)
    d=np.stack([np.clip(rng.normal(0,1e5,y.shape),-.5*g,.5*g),g],-1)
    score=Score(synthetic=(g,d,y));score.target_factor=rng.uniform(.9,1.1,(3,5))
    x=np.array([.012345,.0001234]);v,j=score.calc(x);errors=[]
    for k in range(2):
        step=np.eye(2)[k]*1e-7
        fd=((score.calc(x+step)[0]-score.calc(x-step)[0])*score.target_factor/2e-7).mean()
        analytic=(j*score.target_factor[...,None]).mean((0,1))[k]
        assert abs(fd-analytic)<.001;errors.append(float(abs(fd-analytic)))
    return dict(passed=True,previous_PIT_synthetic=previous,bank_selection_reproducible=True,
                bank_selection_signature='(library_count,origin) only; fixedseed+cell index; no truth/forecast/near-neighborids',
                without_replacement=True,cross_seed_event_mass_one=True,old_target_gradient_error=errors,
                no_new_DEV_scores=True)

def main():
    result=checks();b.base.guard()
    paths=[b.PIT/n for n in ['pit_core.py','pit_fit.py','register.py','protocol.json','source_registration.json','runs/frozen.json']]
    paths += [b.PIT/'runs/experts'/name/f'{o}.npy' for o in b.DEV for name in ['prior_mape','global_mape']]
    paths += [b.TARGET/f'{o}.npy' for o in b.DEV]
    b.write(b.ROOT/'protocol.json',dict(created_unix=time.time(),data=b.ev.Data().fingerprint,
        objective_reference=b.TARGET.relative_to(b.P).as_posix(),current_reference=b.G.relative_to(b.P).as_posix(),
        objective='User clarified cumulative>=1% relative to old fixed target, not latest+1%; current must still improve>=4metricmeans,majoritywindows,overallmean and2%guards.',
        development=b.DEV,confirmation=b.CONF,final=1728,seeds=b.SEEDS,methods=b.METHODS,eligible_methods=b.MAIN,
        total_fits=24,protected_subsets=b.EXCLUDES,ratio_tolerance=b.TOL,
        inputs={x.relative_to(b.P).as_posix():b.sha(x) for x in paths},
        rationale='Prior PIT local methods failed; seed42 shuffled diagnostic was actually eligible. New explicit post-DEV hypothesis tests feature-independent random sublibrary bagging; no claim similarity retrieval helped.',
        bank='Each querycell has5 uniform60-row draws without replacement from ALL fully mature library rows. RNG SeedSequence([fixedseed,origin,cell]); no history features,forecastvalues,descriptorids or outcomes used to draw.',
        library='Reuse c256 nine-quantile same-model PIT records with full289 labels m+289<=queryorigin; clock alignment as prior. Source hashes recursively verified; no GPU/new native inference in DEV.',
        PIT='Same central [.1,.9] model PIT interpolation, flat-knot midrank,values>=1,query quantile inverse,99 uniformrankprior and0.5empirical shrinkage as frozen PIT. Tail guarantees unavailable.',
        point_bag='Compute inverse-event-multiplicity mass for each of5 banks perh, then MAPE lower weighted median of0.5prior+0.5bank. Equal arithmetic average of five points; no bestseed choice.',
        distribution_bag='Concatenate300records first, inverse-event-multiplicity across ALL5 banks separately perh,normalize; then one MAPE point from0.5prior+0.5pooledbank.',
        global_control='Exact previous deterministic all-mature-library MAPE point, sameprior/decision. Diagnostic only. It differs from small-bank nonlinear point averaging and finite300-event pooling.',
        original_single_seed='Original shuffled42 row remains prior diagnostic, not a newly eligible candidate and not same as the feature-independent new seed42 bank. No seed-level coefficient fitting.',
        equation='p=g+alpha*clip(g/(g+1e6)*(calibratedPoint-priorMAPE),-.5g,.5g)+cal*g;alpha[0,.6],cal+/-0.005;nonnegative>=.695g.',
        optimizer='24fits=3directions×6protectionsets+6cal-only. SLSQP zero start analyticgradient maxiter300 ftol1e-11; old-target15ratio mean+.001alpha²+.01cal².',
        constraints='EachDEVfoldmetric against CURRENT and OLD target<=1.02; protected all5/each4 means againstCURRENT<=1. Ratio feasibility1e-8,no extra margin.',
        selection='Only two baggingmethods eligible; finitebounded feasible and actualCURRENT>=4meanwins,overallmeanlower,majorityfolds. Prefer5currentmeans then oldtargetDEVgain rounded7 descending,coefnorm,name;<=2distinct. Optimizer status reported not required. Fixed order after globalfreeze; no CONF selection/retuning.',
        sensitivity='All5seed predictions saved. Report fixed-coefficient perseed sensitivity diagnostically; never choose seed by score.',
        exposure='This study follows already-seen priorDEV results. Historical windows repeatedly exposed/overlap; not blind.',
        no_GPU=True,no_new_model=True))
    sources=[b.ROOT/n for n in ['bag_core.py','bag_fit.py','register.py']]+[b.ev.R/'evaluation.py',b.ev.R/'baseline_registration.json',b.P/'lstm_scratch/lstm_lab/core.py']
    b.write(b.ROOT/'source_registration.json',dict(protocol_sha256=b.sha(b.ROOT/'protocol.json'),sources={x.relative_to(b.P).as_posix():b.sha(x) for x in sources}))
    b.write(b.ROOT/'cpu_verification.json',dict(**result,source_registration_sha256=b.sha(b.ROOT/'source_registration.json')))
    b.write(b.ROOT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__,GPU=False))
    print('BAG_REGISTERED',b.sha(b.ROOT/'protocol.json'),b.sha(b.ROOT/'source_registration.json'),flush=True)

if __name__=='__main__':main()
