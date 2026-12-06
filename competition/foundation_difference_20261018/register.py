"""Register a finite decomposition matrix before GPU or DEV evaluation."""
from pathlib import Path
import sys,time
import runtime as r
def main():
    root=r.ROOT;P=r.P;assert not (root/'protocol.json').exists()
    old=r.read(P/'foundation_toto_20261018/protocol_v2.json')
    assert r.read(root/'runs/cpu_checks.json')['passed']
    protocol=dict(created_unix=time.time(),data=r.c.Data().fingerprint,configs=r.configs(),
        checkpoint=old['checkpoint'],development=r.c.DEV,confirmation=r.c.CONF,final=1728,
        native_model='Toto2.0-1B, joint217, FP32, seed42, toto-2==2.0.0, TF32off, alltrue mask, series_ids0, horizon289,decode_block_sizeNone. Reuse existing pinned weights; no training/download.',
        transforms=dict(difference='y[t]-y[t-288]',logratio='log1p(y[t])-log1p(y[t-288])',asinh_difference='asinh((y[t]-y[t-288])/s); s=max(prefix mean,1)'),
        input='Only lag288 pairs inside visible prefix. Last min(available changes,context) rounded down to32, dropping oldest only. No target leakage/padding/imputation. Negative changes retained.',
        inverse='For h0..287 add predicted change to observed y[o+h-288] in the appropriate scale. For h288 reuse projected reconstructed p[0], never y[o]. Per-step floor0; no upper clip; overflow aborts before scoring. Use native median only, not other quantile selection. The recursive last point is a point approximation, not claimed calibrated sum quantile.',
        deterministic_expert='seasonal_zero: all zero innovations, identical across transforms, lag288 repeat; only one expert/control. Eligible only as seasonal method, not evidence for pretrained model contribution.',
        experts=7,structures=['component_replace','independent'],fits=84,calibration_controls=6,
        references=dict(target='accuracy_seed_next/runs/objective_blend/equal_average',published='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'),
        formula='g published,b target,q0 oldToto raw576median,q newpoint. Replace d=.5434514105979565*b/(b+1e6)*(q-q0),p=(1+cal)g+alpha*d,alpha[0,1],alpha<=1+cal. Independent d=g/(g+1e6)*(q-g),alpha[0,.6]. cal[-.005,.005]. All predictions nonnegative by constraints.',
        optimizer='SLSQP zero init analytic gradient,maxiter300,ftol1e-11; mean15targetDEVratios+.001alpha^2+.01cal^2. Calibration control .01cal^2.',
        constraints='Dualreference each fold/metric ratio<=1.02; protected mean metrics vs published<=.9999. Six subsets all5 or each4. Ratio tolerance1e-8.',
        selection='Dualreference actual>=4mean improvements>1e-8ratio,meanlower,majorityfoldsbetter,worst<=1.02+1e-8. Prefer five published metric wins; freeze at most2distinct(best5 then bestmean), rank targetmeanerror rounded7decimals,coeffnorm,name. If control seasonal expert wins identify it as seasonal benefit.',
        confirmation_procedure='One evaluation of frozen candidates, no new quantiles/parameters. Recommend FIRST qualified candidate in frozen DEV order, not ranking on CONF. Empty freeze stops. Official CSV only if frozen exists; failing CSV research only.',
        disclosure='All historical windows exposed repeatedly and overlapping, not independent blind validation. New protocol differs from old raw/asinh input transform by lag288 target differencing and causal seasonal reconstruction.',
        provenance=dict(derived_fitter='foundation_toto_scale_20261018/fit_scale.py',sha256=r.c.sha(P/'foundation_toto_scale_20261018/fit_scale.py')),
        sources=[dict(url='https://otexts.com/fpp3/arima.html#seasonal-differencing',role='Classical lag-m differences; no guarantee for this model'),dict(url='https://github.com/DataDog/toto/blob/main/toto2/README.md',role='Official joint multivariate forecast/quantile API; frozen installed version used')],
        no_external_truth_or_teacher_training=True,competition_submission=False)
    r.write(root/'protocol.json',protocol)
    sources=[root/n for n in ['runtime.py','fit.py','cpu_checks.py','register.py','protocol.json','runs/cpu_checks.json']]
    sources += [P/n for n in ['branch_transfer_20261018/branch.py','innovation_20261018/common.py','lstm_scratch/lstm_lab/core.py','foundation_toto_20261018/run_v2.py','foundation_toto_20261018/protocol_v2.json','foundation_gate_20261018/runs/frozen.json']]
    inputs={}
    for o in r.c.DEV:
        for relative in [f'accuracy_seed_next/runs/objective_blend/equal_average/{o}.npy',f'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6/{o}.npy',f'foundation_toto_20261018/runs_v2/forecasts/raw_joint_c576/{o}.npy',f'foundation_toto_20261018/runs_v2/forecasts/raw_joint_c576/{o}.json']:
            inputs[relative]=r.c.sha(P/relative)
    r.write(root/'source_registration.json',dict(created_unix=time.time(),protocol_sha256=r.c.sha(root/'protocol.json'),source_sha256={p.relative_to(P).as_posix():r.c.sha(p) for p in sources},development_input_sha256=inputs,DEV_scores_not_read=True))
    print('DIFFERENCE_REGISTERED',r.c.sha(root/'protocol.json'),r.c.sha(root/'source_registration.json'),flush=True)
if __name__=='__main__':main()
