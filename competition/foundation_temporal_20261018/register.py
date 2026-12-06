"""Write the finite temporal-resolution protocol before GPU predictions or scores."""
import sys, time
sys.dont_write_bytecode = True
import temporal as t

def main():
    previous = t.read(t.P/'foundation_toto_20261018/protocol_v2.json')
    t.write(t.ROOT/'protocol.json', dict(
        created_unix=time.time(), data=t.c.Data().fingerprint,
        development=t.c.DEV, confirmation=t.c.CONF, final=1728,
        configs=t.configs(), original_reference=t.c.BASE.relative_to(t.P).as_posix(),
        published_reference=t.G.relative_to(t.P).as_posix(),
        checkpoint=dict(**previous['checkpoint'], local_directory='foundation_toto_20261018/checkpoint'),
        runtime=dict(package='toto-2==2.0.0', environment='.venv-tirex2', group='all217joint',
                     seed=42, dtype='float32', quantile=.5, native_quantiles=[.1,.2,.3,.4,.5,.6,.7,.8,.9],
                     decode_block_size=None, has_missing_values=False, strict_deterministic=True,
                     SDPA='MATH', TF32=False, CUBLAS_WORKSPACE_CONFIG=':4096:8'),
        matrix=dict(new_aggregate_experts=6, new_fullprefix_raw_control=1,
                    subsets=t.EXCLUDES, new_fits=42,
                    cached_raw576_control_fits=6, calibration_control_fits=6, total_fits=54,
                    both_raw_controls_eligible=True, calibration_only_eligible=False,
                    constant_block_upsampling='diagnostic-only, no coefficient fitting or selection'),
        hypothesis='Most existing DEV squared error is in block-average levels. A pretrained model on aggregated histories may predict those levels differently from old Ridge or smoothing-only experiments.',
        input='For k=3/6/12 and rawfullprefix control k=1, n=floor(floor(origin/k)/32)*32; use rows[origin-n*k:origin], reshape(n,k,217), arithmetic mean. Blocks are origin-relative, not necessarily calendar hours. Aggregate raw flow before raw/asinh transform. Asinh scale=max(full visible prefix cell mean,1). No future targets or covariates. No1152cap; origin1728 memory preflight before scoredDEV is required.',
        horizon='Predict exactly288/k coarse points covering first288fine points. No incomplete block prediction needed. The289th correction is exactly0; only the shared global calibration may affect it. Origin1439 has its own block phase; no index0 assumption.',
        inverse='Only native q.5 used. float64 sinh for asinh, then nonnegative projection. Overflow or nonfinite values fail; never silently choose a clipping threshold. Monotone inverse of a median is a median of a coarse variable, not an asserted fine mean.',
        correction='m=mean(g first288 reshaped by k); r=clip(q/m,.5,1.5); zero-m blocks use r=1. d=g*(r-1) within each block, d[288]=0. p=(1+cal)*g+alpha*d. Raw5 control uses k=1 and its first288 cached median points under exactly the same bound/penalty.',
        bounds=dict(alpha=[0,1], calibration=[-.005,.005], guaranteed_nonnegative_lower_bound='.495*g'),
        objective='Mean15DEV error ratios versus originaltarget + .001alpha^2 + .01cal^2. SLSQP zero initialization, analytic gradients, maxiter300,ftol1e-11. Calibration-only penalty .01cal^2.',
        constraints='Each DEV foldmetric versus target and published <=1.02. All5 or each possible4 published mean ratios<=1, with no extra .9999 margin. Ratio tolerance1e-8 for feasibility and selection, not objective loss.',
        selection='Finite bounded outputs satisfying exact registered constraints are checked even if optimizer_success=False, with nonconvergence explicitly disclosed. Both references must have>=4 actual mean improvements>1e-8, mean ratio<1-1e-8, majorityDEV means<1-1e-8, maxfoldmetric<=1.02+1e-8. Rank actual5published first, descending round(target gain percent,7), coefficient squarednorm, name. Freeze at most2 distinct predictions. Raw5 winning is a control result, not a temporal aggregation contribution; rawfullprefix winning is context contribution.',
        confirmation_procedure='After DEV freeze and explicit parent release only; evaluate fixed candidates once, in DEV frozen order; first ALL6-qualified candidate is recommended. Never select by CONF score or change its coefficients. Emptyfreeze stops before CONF/final.',
        ratio_tolerance=t.TOL,
        exposure='All historical windows repeatedly inspected and overlapping; this is further retrospective exploration, not independent blind validation.',
        controls='Published g unchanged, newrawfullprefix5min median control with matching32alignment, oldcachedraw576 reference under sameformula, calibration-only fits, unfitted constant-block upsampling; shape retention identity at q=m.',
        prior_attempts=[
            dict(path='fusion_innovation_20261018/README.md', difference='Old coarse Ridge36 models and QRF12 models failed; no pretrained coarse-history inference.'),
            dict(path='accuracy_shape_next/protocol.json', difference='Old DCT/Gaussian/median acted on existing predictions; no new coarse forecast.'),
            dict(path='fusion_online_next/README.md', difference='Old mature-residual EMA/seasonal correction; no new temporal resolution.'),
            dict(path='fusion_regime_next/README.md', difference='Old historical regime gates combine existing experts.'),
            dict(path='fusion_mean_next/README.md', difference='Old signed combinations and load groups; no new input aggregation.'),
            dict(path='fusion_margin_next/README.md', difference='Old load/horizon gates; no independent coarse model.')],
        diagnostic_evidence=dict(path='temporal_round_20261018/diagnostics_development.json',
            sha256=t.c.sha(t.P/'temporal_round_20261018/diagnostics_development.json'),
            description='RootDEV blockmean error energy15/30/60minutes=83.68/74.01/65.16percent; impossible futuremean oracle is not an expected improvement, a forecast, or a formal upper bound. Hardhourly proportional correction can harmMAPE.'),
        sources=[
            dict(url='https://fpp.robjhyndman.com/publications/temporal-hierarchies/', role='Original temporal hierarchy motivation; not a reproduction or performance guarantee.'),
            dict(url='https://arxiv.org/abs/2407.02367', role='Original counterexample/restricted optimality results show aggregation is not uniformly beneficial.'),
            dict(url='https://github.com/DataDog/toto', role='Official9quantile joint API; reuse pinned installed model, no new download or finetuning.')],
        current_stage='CPU correctness only. GPU/CONF require parent scheduling.'))
    sources=[t.ROOT/n for n in ['temporal.py','register.py','cpu_checks.py','runtime.py','fit.py']]
    sources += [t.P/p for p in ['innovation_20261018/common.py','lstm_scratch/lstm_lab/core.py',
        'branch_transfer_20261018/branch.py','foundation_toto_20261018/protocol_v2.json',
        'foundation_toto_20261018/run_v2.py','foundation_gate_20261018/predict_frozen.py']]
    inputs=[p for o in t.c.DEV for p in [t.G/f'{o}.npy',t.c.BASE/f'{o}.npy',t.SMALL/f'{o}.npy',t.SMALL/f'{o}.json']]
    t.write(t.ROOT/'source_registration.json',dict(protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),
        source_sha256={p.relative_to(t.P).as_posix():t.c.sha(p) for p in sources},
        development_input_sha256={p.relative_to(t.P).as_posix():t.c.sha(p) for p in inputs}))
    print('REGISTERED',t.c.sha(t.ROOT/'protocol.json'),t.c.sha(t.ROOT/'source_registration.json'),flush=True)

if __name__=='__main__':main()
