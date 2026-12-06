"""Register the finite matrix and bind all executable sources before inference."""
import sys,importlib.metadata
import composition as r

def main():
    inputs={}
    for o in r.DEV:
        for p in [r.G/f'{o}.npy',r.TARGET/f'{o}.npy',r.native_path('raw_closure_control',o),r.native_path('raw_closure_control',o).with_suffix('.json')]:inputs[p.relative_to(r.P).as_posix()]=r.sha(p)
    protocol=dict(status='registered_before_new_native_DEV_and_scores',current_reference=r.G.relative_to(r.P).as_posix(),
        historical_target=r.TARGET.relative_to(r.P).as_posix(),baseline_registration_sha256=r.sha(r.P/'mechanism_round_20261020/baseline_registration.json'),
        data=r.ev.Data().fingerprint,development=r.DEV,confirmation=r.CONF,formal_origin=1728,
        historical_exploration=True,blind_test=False,new_confirmation_authorized=False,
        mechanism='Forecast within-timestamp cross-sectional shares, retain current predicted network total; independent of fixed full-rank PCA coordinates.',
        main=r.MAIN,diagnostic_control='raw_closure_control uses existing same-context raw Toto joint median normalized into shares; same bounded projection and fitting penalty.',
        pure_calibration_controls=6,total_fits=24,subsets='all5 and each leave-one-out4; no extra positive-margin rule',
        input=dict(context=576,horizon=289,raw_share='(y+1)/sum_cells(y+1)',clr_share='log1p(y)-mean_cells(log1p(y))',
            pseudocount=1,layout='C-contiguous float64 preprocessing then C-contiguous float32 [217,576]',
            visible='Only [origin-576,origin), all cells past; future features contain no true totals/shares or other-cell truths.'),
        output=dict(native_shape=[9,217,289],point='q50 only',raw_share='max(native_q50,1e-12), then row-normalize',
            clr_share='stable softmax(native_q50) across cells',control='max(raw_q50,0)+1 then row-normalize',
            projection='q=clip(k*share,.5g,1.5g); solve k independently for each h by80 fixed bisection steps so sum(q)=sum(g).',
            direction='q-g',prediction='g+alpha*(q-g)+cal*g',alpha_bounds=[0,1],cal_bounds=[-.005,.005],
            nonnegative='p>=.495g',total='sum(p)=(1+cal)*sum(g); direction itself conserves total',step289='same full rule, no modulo or partial block'),
        optimization=dict(objective='mean15current-error-ratios+.001alpha^2+.01cal^2',initial=[0,0],method='SLSQP analytic gradients',
            maxiter=300,ftol=1e-11,current_protected_means_max=1,dual_reference_foldmetric_ratio_max=1.02,tolerance=1e-8,
            convergence_not_required_for_finite_feasible_proposal=True),
        retention=dict(main_only=True,actual_gate='current and oldtarget >=4 means, majority DEV windows, overall mean gain, worstfoldmetric<=2%+ratio_tol',
            attribution='current mean gain must beat same-excluded pure cal AND raw closure controls by >1e-6 percentage points',
            priority='5metric means first, current gain rounded7 descending, coefficient norm, name',maximum=2,
            confirmation='wait for parent global_frozen; no CONF if empty; no score-dependent change'),
        checkpoints_new=0,checkpoint=dict(repository='Datadog/Toto-2.0-1B',revision='1604e1a5242884fb9848f88c4ced14f4dc62d9d3',files={
            'foundation_toto_20261018/checkpoint/config.json':'c8aa025e7155b78e01e257f79ec1cf610205b720007bc7369f7fc6acf2328eed',
            'foundation_toto_20261018/checkpoint/model.safetensors':'eabb9dfae622fdb2f19744a46f1e9c4e5ed6ee0d3c6cba7c227865d39974658f'}),
        compute=dict(native_DEV_count=6,repeat_count=2,reload_count=2,precision='FP32 MATH SDPA',seed=42,deterministic=True,shared_environment_unchanged=True),
        sources=[dict(url='https://rss.onlinelibrary.wiley.com/doi/10.1111/j.2517-6161.1982.tb01195.x',role='Aitchison compositional log-ratio principle'),
            dict(url='https://www.sciencedirect.com/science/article/pii/S0169207017300043',role='Compositional forecasting motivation, not a state-space replication'),
            dict(url='https://scikit.bio/docs/latest/generated/skbio.stats.composition.clr.html',role='Official CLR definition'),
            dict(url='https://github.com/scikit-bio/scikit-bio/blob/main/skbio/stats/composition/_base.py',role='Official CLR/inverse reference, no package installation')],
        dedup=['Old logratio is same-cell daily log difference, not within-time cross-sectional CLR.',
            'Old temporal aggregation changes time resolution; shares retain all5minute timestamps.',
            'Parent PCA uses a fixed full-rank linear coordinate change; this removes time-varying total and holds forecast total fixed.',
            'Crosssection total oracle diagnostic motivated abandoning total-level correction, not proof that share prediction will succeed.'],
        discarded_total_diagnostic_sha256=r.sha(r.P/'foundation_crosssection_20261022/diagnostics_development.json'),inputs=inputs)
    r.write(r.ROOT/'protocol.json',protocol)
    paths=[r.ROOT/n for n in ['composition.py','runtime.py','fit.py','cpu_checks.py','register.py']]
    paths +=[r.P/'mechanism_round_20261020/evaluation.py',r.P/'mechanism_round_20261020/baseline_registration.json',r.P/'lstm_scratch/lstm_lab/core.py']
    r.write(r.ROOT/'source_registration.json',dict(protocol_sha256=r.sha(r.ROOT/'protocol.json'),sources={p.relative_to(r.P).as_posix():r.sha(p) for p in paths},before_native_DEV=True,before_DEV_scores=True))
    r.write(r.ROOT/'environment_cpu.json',dict(python=sys.version,versions={k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas']}))
    print('REGISTERED',r.sha(r.ROOT/'protocol.json'),r.sha(r.ROOT/'source_registration.json'))

if __name__=='__main__':main()
