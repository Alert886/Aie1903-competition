"""Registration and synthetic CPU checks, before native inference and new scores."""
import time,sys
import numpy as np
import race_core as r
from fit import Score,penalty

def checks():
    rng=np.random.default_rng(42);values=rng.uniform(1,2e6,(1728,217))
    for o in [576,*r.DEV,1152,1439,1728]:
        memories=r.memory_origins(o);assert memories and all(m+r.H-1<o for m in memories)
        poison=values.copy();poison[o:]=1e12
        np.testing.assert_array_equal(r.inputs(values,o),r.inputs(poison,o))
        np.testing.assert_array_equal(r.inputs(values,o),r.inputs(values[:o],o))
        for m in memories:
            ix=r.phase_indices(o,m)
            assert ix[288]==ix[0] and sorted(ix[:288])==list(range(288))
            for h in [0,31,287,288]:assert (m+ix[h])%288==(o+h)%288
    assert r.memory_origins(576)==[256]
    mask,_=r.robust_mask(np.zeros((60,289)));assert mask.all()
    rows=rng.normal(0,1,(60,289));rows[-1]+=100
    mask,_=r.robust_mask(rows);assert not mask[-1] and mask.sum()>=30
    y=rng.uniform(1e4,2e6,(3,289,217));b=y*rng.uniform(.7,1.3,y.shape)
    d=np.stack([np.clip(rng.normal(0,1e5,y.shape),-.5*b,.5*b),b],-1)
    score=Score(synthetic=(b,d,y));x=np.array([.012345,.0001234]);v,j=score.calc(x);errs=[]
    for k in range(2):
        step=np.eye(2)[k]*1e-7;err=float(abs((score.calc(x+step)[0]-score.calc(x-step)[0])/2e-7-j[...,k]).max())
        assert err<.001;errs.append(err)
    for i,p in enumerate(score.predictions(x).values()):
        ref=r.ev.metrics(y[i],b[i]);m=r.ev.metrics(y[i],p)
        np.testing.assert_allclose(v[i],[m[k]/ref[k] for k in r.ev.KEYS],atol=1e-11,rtol=0)
    for alpha in [0.,1.]:
        for cal in [-.005,.005]:assert (b+d@np.array([alpha,cal])>=.495*b-1e-8).all()
    return dict(passed=True,synthetic_only=True,gradients_max_abs=errs,all_cell_future_poison=True,
                truncation=True,mature_label_boundary=True,cyclic_289_repeats_first=True,MAD_outlier=True,
                canonical_metrics=True,nonnegative_bound='.495*g',no_new_DEV_scores=True)

def register():
    result=checks();r.ev.verify_baseline()
    r.write(r.ROOT/'protocol.json',dict(created_unix=time.time(),data=r.ev.Data().fingerprint,
        objective_reference=r.G.relative_to(r.P).as_posix(),baseline_registration_sha256=r.sha(r.ev.R/'baseline_registration.json'),
        goal='>=1% mean five-error-ratio reduction versus restored latest baseline; four metric means, majority windows, worst <=2%.',
        development=r.DEV,confirmation=r.CONF,final=1728,ratio_tolerance=r.TOL,methods=r.METHODS,
        eligible_method=r.MAIN,matched_controls=r.METHODS[1:],fits=48,protected_subsets=r.EXCLUDES,
        checkpoint=dict(repo='Datadog/Toto-2.0-1B',revision='1604e1a5242884fb9848f88c4ced14f4dc62d9d3',
            files={'config.json':'c8aa025e7155b78e01e257f79ec1cf610205b720007bc7369f7fc6acf2328eed',
                   'model.safetensors':'eabb9dfae622fdb2f19744a46f1e9c4e5ed6ee0d3c6cba7c227865d39974658f'}),
        native='Same raw context256 Toto1B joint217 cells, FP32 MATH deterministic seed42. q.5 projected nonnegative. Library and query regenerated together; no old different-context predictions mixed.',
        native_DEV_origins=r.needed(r.DEV),memory_only_origins=[o for o in r.needed(r.DEV) if o not in r.DEV],
        native_roles='Origin576 native is historical library material for later DEV query, not a CONF query expert or evaluation.',
        library='Origins256+64k; all289 labels mature: m+289<=queryorigin. All217cells follow same cutoff. K60 fixed.',
        retrieval='Per-cell prefixmean/std normalization; concatenate last256 context /sqrt256 and289 forecast /sqrt289. Squared Euclidean stable nearest60 across mature origins/cells. No future truth in descriptor.',
        residual='(truth-prefixmodelprediction)/max(historymean,1), only fully mature labels. Queryhistorymean rescales. Residual correction clipped +/-0.5q.',
        clock='Use first288 residuals cyclic index(queryorigin-memoryorigin+h)%288; h288 repeats phase0. Original h-aligned residual is diagnostic ablation.',
        limitation='Descriptors remain relative-h, not clock-aligned. This tests residual phase alignment, not fully phase-invariant retrieval. No trained XGB utility gate, not full RACE reproduction.',
        MAD='Neighbor mean departure and centered residual std, robust z with1.4826MAD/std fallback; max(abs(mean z),positive std z)<=2.5; at least half retained, stable least anomaly fallback.',
        permutation='Residual library rows permuted seed42+queryorigin while selected descriptor distances unchanged; use shuffled source phase/scales.',
        fusion='p=g+alpha*clip(qcorrected-g,-.5g,.5g)+cal*g; alpha[0,1],cal+/-0.005; p>=.495g.',
        optimizer='SLSQP zero initial, analytic gradients, maxiter300 ftol1e-11; mean15DEV error ratios + .001alpha^2+.01cal^2. Calibration-only same .01cal^2.',
        constraints='Every foldmetric<=1.02; selected all5/each4 mean<=1. Feasibility tolerance1e-8, no extra positive margin.',
        selection='Only main method eligible. Finite bounded feasible coefficients with actual4means, majorityDEVwindows and meanerror reduction; optimizer convergence reported but not necessary. Prefer5means then gain rounded7 descending, coefficient squarednorm, name. <=2 distinct. Controls reported; control superiority prevents attributing raw expert benefit to retrieval.',
        confirmation_procedure='Wait parent global freeze before CONF query expert generation/scoring. Fixed DEV order first eligible ALL candidate, never CONF reweighting.',
        provenance='All querycells retain neighbor origins/cells/distances/scales/phaseindices/keepmask. Example cells preselected by q load ranks0/108/216.',
        exposure='All historical validation windows repeatedly exposed and overlapping; exploratory backtest, not blind.',
        literature=[dict(url='https://arxiv.org/html/2610.00405v1',role='RACE-TF motivation, independently implemented simplified consensus; no public repository found.')]))
    sources=[r.ROOT/n for n in ['race_core.py','native.py','fit.py','register.py']]
    sources += [r.ev.R/'evaluation.py',r.ev.R/'baseline_registration.json',r.P/'lstm_scratch/lstm_lab/core.py']
    r.write(r.ROOT/'source_registration.json',dict(protocol_sha256=r.sha(r.ROOT/'protocol.json'),
        sources={p.relative_to(r.P).as_posix():r.sha(p) for p in sources}))
    r.write(r.ROOT/'cpu_verification.json',dict(**result,protocol_sha256=r.sha(r.ROOT/'protocol.json'),
        source_registration_sha256=r.sha(r.ROOT/'source_registration.json')))
    r.write(r.ROOT/'environment_cpu.json',dict(python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__))
    print('REGISTERED',r.sha(r.ROOT/'protocol.json'),r.sha(r.ROOT/'source_registration.json'),flush=True)

if __name__=='__main__':register()
