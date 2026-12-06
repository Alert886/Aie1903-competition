"""Frozen descriptive diagnostics only; no new weights, thresholds or selection."""
import sys
sys.dont_write_bytecode=True
import fit_timemoe as f
import numpy as np
def main():
    frozen=f.frozen();dev=f.read(f.ROOT/'runs/development.json');native=[]
    for structure in f.STRUCTURES:
        pred={o:f.expert(structure,o) for o in f.c.DEV};score=f.Score(structure);_,gradient=score.calc(np.zeros(2))
        native.append(dict(name=structure,published=f.report(pred,f.c.DEV,f.G),target=f.report(pred,f.c.DEV,f.c.BASE),
            local_gradient_at_zero={ref:gradient[ref].mean(0).tolist() for ref in ['target','published']},gradient_columns=['expert_weight','calibration'],diagnostic_only=True))
    nonzero=sorted([r for r in dev['candidates'] if r['coefficients'][0]>1e-8],key=lambda r:-r['published']['mean_gain_percent'])
    task=[f.read(p) for p in sorted((f.ROOT/'runs/forecasts').glob('*/*.json'))]
    result=dict(status='empty_DEV_freeze' if not frozen['selected'] else 'frozen_selected',selected=[r['name'] for r in frozen['selected']],
        expert_fits=48,matched_calibration_controls=6,native_DEV=native,best_nonzero_candidate=nonzero[0] if nonzero else None,
        nonzero_expert_count=len(nonzero),all_optimizer_success=all(r['optimizer_success'] for r in dev['candidates']+dev['controls']),
        actual_coefficient_max=max(abs(r['coefficients'][0]) for r in dev['candidates']),all_calibration_weights_exactly_zero=all(r['coefficients'][-1]==0 for r in dev['candidates']+dev['controls']),
        inference_tasks=task,environment=f.read(f.ROOT/'environment_runtime.json'),
        protocol_sha256=f.c.sha(f.ROOT/'protocol.json'),source_registration_sha256=f.c.sha(f.ROOT/'source_registration.json'),frozen_sha256=f.c.sha(f.ROOT/'runs/frozen.json'),
        historical_windows_previously_exposed=True,independent_blind_validation=False,official_competition_submission=False,
        no_random_seed_selection=True,seed_scope='Deterministic point model, fixed42 for runtime; no stochastic draws or seed sensitivity claim.',
        anchor_gain_is_not_new_model_gain=True)
    if (f.ROOT/'runs/confirmation.json').exists():result['confirmation']=f.read(f.ROOT/'runs/confirmation.json')
    f.write(f.ROOT/'delivery_summary.json',result)
    for row in native:print(row['name'],row['published']['mean_gain_percent'],row['published']['metric_gain_percent'])
    print('SUMMARY_OK',len(nonzero),'nonzero',flush=True)
if __name__=='__main__':main()
