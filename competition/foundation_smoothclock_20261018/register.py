"""Register the approved finite mechanism before native inference or fitting."""
import sys,time
sys.dont_write_bytecode=True
import smoothclock as t
def main():
    proposal=t.read(t.ROOT/'proposal.json');previous=t.read(t.P/'foundation_toto_20261018/protocol_v2.json')
    t.write(t.ROOT/'protocol.json',dict(created_unix=time.time(),data=t.c.Data().fingerprint,
        development=t.c.DEV,confirmation=t.c.CONF,final=1728,configs=t.configs(),
        original_reference=t.c.BASE.relative_to(t.P).as_posix(),published_reference=t.G.relative_to(t.P).as_posix(),
        proposal_sha256=t.c.sha(t.ROOT/'proposal.json'),approved_design=proposal,
        checkpoint=dict(**previous['checkpoint'],local_directory='foundation_toto_20261018/checkpoint'),
        matrix=dict(native_configs=4,DEV_native_predictions=12,objectives=t.OBJECTIVES,subsets=t.EXCLUDES,
            candidate_fits=48,calibration_control_fits=12,total_fits=60,raw_ma1_eligible=True,calibration_eligible=False),
        runtime=dict(package='toto-2==2.0.0',environment='.venv-tirex2',seed=42,dtype='float32',
            strict_deterministic=True,SDPA='MATH',TF32=False,CUBLAS_WORKSPACE_CONFIG=':4096:8',
            group='all217joint',horizon=289,quantile=.5,native_quantiles=[.1,.2,.3,.4,.5,.6,.7,.8,.9],
            first_unscored_memory_preflight_origin=1728,repeat_mutation_truncation_and_reload_first_DEV_all4=True),
        constraints='Both target and latest current per-foldmetric ratios<=1.02. Protected current metricmeans<=1; balanced additionally overallcurrentmean<=1 and z>=protectedcurrentmeans. No .9999 improvement margin.',
        ratio_tolerance=t.TOL,optimizer=dict(method='SLSQP',maxiter=300,ftol=1e-11,analytic_jac=True,
            initial_alpha=0.,initial_calibration=0.,initial_z=1.,nonconverged_feasible_proposals_checked=True),
        selection='Both references require >=4 metricmeans<1-1e-8, mean<1-1e-8, majority foldmeans<1-1e-8, maxfoldmetric<=1.02+1e-8. Prefer actual5current means; descending round(targetgainpercent,7), physical coefficient squarednorm excluding epigraph, name. At most2 distinct forecasts, calcontrols never eligible.',
        confirmation_procedure='No CONF inference or scores until parent binds all branches in calibration_round_20261018 global_frozen and issues confirmation_release. Fixed DEV frozen order; first ALL6qualified candidate, no CONF ranking or refit.',
        disclosure='All historical windows are overlapping and repeatedly exposed; retrospective exploration, never blind independent validation. Filtering is a bounded heuristic correction, not deconvolution or exact coherence.',
        sources=proposal['sources']))
    files=[t.ROOT/n for n in ['smoothclock.py','run_smooth.py','fit.py','cpu_checks.py','register.py','audit.py',
        'diagnostics.py','diagnostic_protocol.json','diagnostics_development.json','proposal.json']]
    files += [t.P/n for n in ['innovation_20261018/common.py','lstm_scratch/lstm_lab/core.py',
        'branch_transfer_20261018/branch.py','foundation_toto_20261018/protocol_v2.json',
        'foundation_gate_20261018/predict_frozen.py','temporal_round_20261018/joint_frozen.json']]
    inputs=[p for o in t.c.DEV for p in [t.G/f'{o}.npy',t.c.BASE/f'{o}.npy']]
    t.write(t.ROOT/'source_registration.json',dict(protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),
        source_sha256={p.relative_to(t.P).as_posix():t.c.sha(p) for p in files},
        development_input_sha256={p.relative_to(t.P).as_posix():t.c.sha(p) for p in inputs}))
    print('SMOOTH_REGISTERED',t.c.sha(t.ROOT/'protocol.json'),t.c.sha(t.ROOT/'source_registration.json'),flush=True)
if __name__=='__main__':main()
