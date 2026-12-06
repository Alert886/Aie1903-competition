"""Post-freeze descriptive diagnostics. Never changes selection or fits new weights."""
import json,sys
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import fit_sundial as f
def main():
    frozen=f.frozen();assert not frozen['selected']
    dev=f.read(f.ROOT/'runs/development.json');rows=[];timings=[]
    for structure in f.STRUCTURES:
        pred={o:f.expert(structure,o) for o in f.c.DEV};score=f.Score(structure)
        _,grad=score.calc(np.zeros(2))
        rows.append(dict(name=structure,published=f.report(pred,f.c.DEV,f.G),target=f.report(pred,f.c.DEV,f.c.BASE),
            seed_diagnostics=[dict(seed=seed,published=f.report({o:np.load(f.ROOT/'runs/forecasts'/f'{structure}_seed{seed}'/f'{o}.npy',allow_pickle=False) for o in f.c.DEV},f.c.DEV,f.G)) for seed in [42,1903,2026]],
            local_gradient_at_zero={name:grad[name].mean(0).tolist() for name in ['target','published']},gradient_columns=['expert_weight','calibration'],diagnostic_only=True))
    for path in sorted((f.ROOT/'runs/samples').glob('*/*/seed*.json')):
        m=f.read(path);timings.append(dict(config=m['config'],origin=m['origin'],seed=m['seed'],seconds=m['inference_seconds'],peak_bytes=m['peak_bytes']))
    summary=dict(status='empty_DEV_freeze',selected=[],original_default_retained=True,additional_CONF_run=False,final_prediction_or_CSV_created=False,
        model='thuml/sundial-base-128m',parameters=f.read(f.ROOT/'environment_runtime.json')['parameters'],
        expert_fits=48,matched_calibration_controls=6,native_sample_tasks=36,draws_per_series=384,
        all_expert_weights_exactly_zero=all(r['coefficients'][0]==0 for r in dev['candidates']),
        all_calibration_weights_exactly_zero=all(r['coefficients'][-1]==0 for r in dev['candidates']+dev['controls']),
        all_optimizer_success=all(r['optimizer_success'] for r in dev['candidates']+dev['controls']),
        best_nonzero_candidate=None,new_gain_vs_published_percent=0.0,
        anchor_DEV_gain_vs_original_target_percent=dev['candidates'][0]['target']['mean_gain_percent'],
        anchor_gain_is_not_new_model_gain=True,native_DEV=rows,inference_tasks=timings,
        protocol_sha256=f.c.sha(f.ROOT/'protocol.json'),source_registration_sha256=f.c.sha(f.ROOT/'source_registration.json'),frozen_sha256=f.c.sha(f.ROOT/'runs/frozen.json'),
        historical_windows_previously_exposed=True,independent_blind_validation=False,
        scope='Failure of the fixed four-input,384-draw,mean/median and bounded two-parameter combination experiment; does not establish that Sundial can never help with other data or designs.')
    f.write(f.ROOT/'delivery_summary.json',summary)
    for row in rows:print(row['name'],row['published']['mean_gain_percent'],row['published']['metric_gain_percent'])
    print('SUMMARY_OK',flush=True)
if __name__=='__main__':main()
