"""Authorized DEV-only diagnostics; never changes root fitting or selection."""
import time
import numpy as np
from review_seed_development import TARGET,HERE,run,c

def main():
    registered=c.read(TARGET/'protocol.json')
    for name,digest in registered['source_sha256'].items():assert c.sha(TARGET/name)==digest
    rows=c.read(TARGET/'runs/screen.json');frozen=c.read(TARGET/'runs/frozen.json')
    selected={r['name'] for r in frozen['selected']};result=[]
    for row in rows:
        coefficients=np.asarray(row['coefficients']);expected=np.mean([s['coefficients'] for s in row['subfits']],axis=0)
        assert np.array_equal(coefficients,expected)
        scopes=c.SEEDS if row['policy']=='seed_robust' else ['mean'];scenarios=[]
        for seed in scopes:
            predictions={}
            for origin in c.DEV:
                base,d,names,_=run.design(origin,row['family'],row['groups'],seed)
                assert names==row['feature_names'];predictions[origin]=np.maximum(base+d@coefficients,0)
            report=c.report(predictions,c.DEV)
            if seed=='mean':assert abs(report['mean_gain_percent']-row['mean_gain_percent'])<1e-9
            minimum=report['weakest_mean_gain_percent'];worst=report['worst_single_deterioration_percent']
            scenarios.append({'scenario':seed,'minimum_mean_gain_percent':minimum,'maximum_fold_metric_deterioration_percent':worst,
                'metric_gain_percent':report['metric_gain_percent'],'constraints_met':minimum>=.002-.00001 and worst<=1+.00001})
        result.append({'name':row['name'],'policy':row['policy'],'selected':row['name'] in selected,
            'subfits_feasible':all(s['feasible'] and s['optimizer_success'] for s in row['subfits']),
            'stored_feasible_is_subfits_only':bool(row['feasible']),
            'averaged_coefficients_exact':True,'final_constraints_met':all(s['constraints_met'] for s in scenarios),
            'final_main_scenario_constraints_met':scenarios[0]['constraints_met'],'scenarios':scenarios,
            'final_common_retention_guard':row['eligible'],'final_preferred_five':row['preferred_five'],
            'final_fallback_four':row['fallback_four']})
    output={'source_sha256':c.sha(__file__),'root_source_sha256':registered['source_sha256'],
        'development_origins':c.DEV,'CONF_arrays_or_scores_read':False,'score_inequality_tolerance':1e-7,
        'constraint_interpretation':'Pair subfits enforce>=.002% per-metric mean gain and<=1% fold-metric deterioration. Their averaged coefficients need not preserve these full-DEV constraints. Registered final common retention instead requires positive overall gain, majority folds, five/four means and<=2%. This diagnostic does not reselect anything.',
        'frozen_sha256':c.sha(TARGET/'runs/frozen.json'),'selection_unchanged':True,'results':result,'created_epoch':time.time()}
    c.write(TARGET/'runs/constraint_diagnostics.json',output)
    c.write(HERE/'constraint_diagnostics_copy.json',output)
    print('DEV diagnostics exported:',len(result),'rows;',sum(not x['final_constraints_met'] for x in result),'miss full-DEV original constraints;',
          'selected constraints:',{x['name']:x['final_constraints_met'] for x in result if x['selected']})

if __name__=='__main__':main()
